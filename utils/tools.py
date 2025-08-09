import requests
import asyncio
import aiohttp
import re
from bs4 import BeautifulSoup
from pypdf import PdfReader
from youtube_transcript_api import YouTubeTranscriptApi

class WebTools:
    async def extract_text_async(self, url, session):
        try:
            async with session.get(url, timeout=5) as response:
                html = await response.text()
                soup = BeautifulSoup(html, "html.parser")
                return soup.get_text()
        except Exception as e:
            return f"Error extracting text from {url}: {str(e)}"

    async def extract_multiple_texts(self, urls):
        async with aiohttp.ClientSession() as session:
            tasks = [self.extract_text_async(url, session) for url in urls]
            return await asyncio.gather(*tasks)

    def extract_text(self, url):
        if "youtube.com" in url or "youtu.be" in url:
            video_id_match = re.search(r'(?:v=|be/)([a-zA-Z0-9_-]+)', url)
            video_id = video_id_match.group(1)
            transcript = YouTubeTranscriptApi.get_transcript(video_id)
            return " ".join([entry["text"] for entry in transcript])
        else:
            html = requests.get(url).text
            soup = BeautifulSoup(html, "html.parser")
            return soup.get_text()

    def web_search(self, query, max_results=5):
        search_url = f"https://search.f0x.gay/?format=json&q={query}"
        response = requests.get(search_url)
        if response.status_code == 200:
            results = response.json()["results"]
            return [result["url"] for result in results][:max_results]
        return []

    def calculate(self, expression):
        try:
            return str(eval(expression))
        except Exception as e:
            return str(e)
        
class PDFProcessor:
    def process_pdf(self, file):
        reader = PdfReader(file)
        text = ""
        for i, page in enumerate(reader.pages, start=1):
            text += f"\nPage {i}: {page.extract_text()}"
        return text