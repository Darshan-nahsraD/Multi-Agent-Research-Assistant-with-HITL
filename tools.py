
"""Web search and scraping tools."""

import os
import socket
import ipaddress
import requests

from urllib.parse import urlparse
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from tavily import TavilyClient
from langchain_core.tools import tool

from guardrails import validate_input, validate_output

load_dotenv()


# Search Tool

@tool
def web_search(query: str) -> str:
    """Search the web for information and source URLs."""

    print("Tavily search started...", flush=True)

    if not validate_input(query):
        return "Blocked: invalid search query."

    try:

        client = TavilyClient(
            api_key=os.environ["TAVILY_API_KEY"]
        )

        results = client.search(
            query=query,
            max_results=3,
            search_depth="basic",
            timeout=20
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
