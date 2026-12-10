
"""Web search and scraping tools."""

import socket
import ipaddress
import requests

from urllib.parse import urlparse
from bs4 import BeautifulSoup
from tavily import TavilyClient
from langchain_core.tools import tool

from guardrails import validate_input, validate_output



# Search Tool

def search_with_key(query: str, api_key: str, allowed_urls: set) -> str:
    """Search the web for information and source URLs."""

    print("Tavily search started...", flush=True)

    if not validate_input(query):
        return "Blocked: invalid search query."

    try:

        client = TavilyClient(
            api_key=api_key
        )

        results = client.search(
            query=query,
            max_results=3,
            search_depth="basic",
            timeout=20
        )

        allowed_urls.update(
            r["url"] for r in results.get("results", [])
            if isinstance(r.get("url"), str)
            and urlparse(r["url"]).scheme in ("http", "https")
        )

        text = "\n\n".join(

            f"Title: {r.get('title', '')}\n"
            f"URL: {r.get('url', '')}\n"
            f"Content: {r.get('content', '')[:500]}"

            for r in results.get("results", [])

        )

        print("Tavily search finished.", flush=True)

        return (
            text if validate_output(text)
            else "No usable search results."
        )

    except Exception as e:

        print(
            f"Tavily error: {type(e).__name__}",
            flush=True
        )

        return "Search failed; do not invent results."


# URL Guardrails

def is_safe_url(url: str) -> bool:

    try:

        parsed = urlparse(url)

        if parsed.scheme not in ("http", "https"):
            return False

        if not parsed.hostname:
            return False

        if parsed.username or parsed.password:
            return False

        if parsed.port not in (None, 80, 443):
            return False

        addresses = socket.getaddrinfo(
            parsed.hostname, None
        )

        return bool(addresses) and all(
            ipaddress.ip_address(a[4][0]).is_global
            for a in addresses
        )

    except (ValueError, OSError):

        return False


# Scraping Tool

@tool
def scrape_url(url: str) -> str:
    """Extract text from a public HTML webpage."""

    print("Scraping webpage...", flush=True)

    if not is_safe_url(url):

        return "Blocked: unsafe URL."

    try:

        with requests.Session() as session:

            session.trust_env = False

            with session.get(
                url,
                headers={"User-Agent": "Mozilla/5.0"},
                timeout=(3, 5),
                allow_redirects=False,
                stream=True
            ) as response:

                if response.status_code != 200:

                    return "Unable to retrieve webpage."

                content_type = response.headers.get(
                    "Content-Type", ""
                ).lower()

                if "text/html" not in content_type:

                    return "Not an HTML webpage."

                data = bytearray()

                for block in response.iter_content(8192):

                    data.extend(block)

                    if len(data) >= 500_000:
                        break

        soup = BeautifulSoup(
            bytes(data[:500_000]),
            "html.parser"
        )

        for tag in soup([
            "script",
            "style",
            "nav",
            "footer"
        ]):

            tag.decompose()

        content = soup.get_text(
            separator=" ",
            strip=True
        )[:2000]

        text = f"Source: {url}\n{content}"

        print("Scraping finished.", flush=True)

        return (
            text if validate_output(text)
            else "Blocked: unusable content."
        )

    except requests.RequestException:

        print("Scraping failed.", flush=True)

        return "Error retrieving webpage."



def create_search_tool(api_key, allowed_urls):
    @tool
    def web_search(query: str) -> str:
        """Search the web for information and source URLs."""
        return search_with_key(query, api_key, allowed_urls)
    return web_search


def create_reader_tool(allowed_urls, api_key):
    @tool
    def scrape_url(url: str) -> str:
        """Extract content from a URL returned by the search tool."""
        if url not in allowed_urls:
            return "Blocked: URL was not returned by search."
        # Delegate fetching to Tavily instead of contacting arbitrary hosts
        # from the public Streamlit server. Uses the visitor's Tavily credits.
        try:
            data = TavilyClient(api_key=api_key).extract(
                urls=[url], extract_depth="basic", timeout=20
            )
            results = data.get("results", [])
            if not results:
                return "Unable to retrieve source."
            content = results[0].get("raw_content") or ""
            if not content.strip():
                return "No usable page content."
            text = f"Source: {url}\n{content[:2000]}"
            return text if validate_output(text) else "Blocked: unusable content."
        except Exception as exc:
            print(f"Source extraction failed: {type(exc).__name__}", flush=True)
            return "Error retrieving source."
    return scrape_url
