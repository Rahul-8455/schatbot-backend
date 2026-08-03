import requests
# pyrefly: ignore [missing-import]
from bs4 import BeautifulSoup
from typing import Optional

class ScraperService:
    @staticmethod
    def scrape_url(url: str) -> Optional[str]:
        """
        Fetches the content of a URL and extracts the main text.
        """
        try:
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
            }
            response = requests.get(url, headers=headers, timeout=10)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.text, 'html.parser')
            
            # Remove script and style elements
            for element in soup(["script", "style"]):
                element.decompose()

            # Get text
            text = soup.get_text()
            
            # Break into lines and remove leading and trailing whitespace
            lines = (line.strip() for line in text.splitlines())
            # Break multi-headlines into a line each
            chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
            # Drop blank lines
            text = '\n'.join(chunk for chunk in chunks if chunk)
            
            return text[:5000] # Cap at 5000 chars for context
        except Exception as e:
            print(f"Scraping error: {e}")
            return None

scraper_service = ScraperService()
