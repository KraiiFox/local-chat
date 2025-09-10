import streamlit as st
import re
import time
import platform
import getpass
import asyncio
import torch
import aiohttp
import json
import requests
import pickle
import datetime
import random
import string
import sqlite3
import json
import asyncio
import os
import html
from mcp_integration import MCPManager
from youtube_transcript_api import YouTubeTranscriptApi
import tiktoken
from urllib.parse import urlparse, quote
from openai import OpenAI
from bs4 import BeautifulSoup
from unidecode import unidecode
from pypdf import PdfReader

torch.classes.__path__ = []

current_time = time.strftime("%A %Y-%m-%d %H:%M %z", time.localtime())

st.set_page_config(
    page_title="Simple Chat",
    page_icon="🦊",
    layout="wide"
)

# --- Random ID ---
def gen_rand_id(k=8): # Slightly longer default ID
    return ''.join(random.choices(string.ascii_lowercase + string.digits, k=k))

DEFAULT_MCP_CONFIG = """
{
  "mcpServers": {}
}
"""

MCP_CONFIG_FILE = "mcp_servers.json"

def get_or_create_eventloop():
    """
    Gets the running asyncio event loop or creates a new one if none exists.
    This is essential for running async code within synchronous frameworks like Streamlit.
    """
    try:
        return asyncio.get_running_loop()
    except RuntimeError:  # 'get_running_loop' raises a RuntimeError if there is no running loop
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        return loop

# --- Session State Initialization ---
def initialize_session_state():

    try:
        with open(MCP_CONFIG_FILE, 'r') as f:
            config_str = f.read()
    except (FileNotFoundError, json.JSONDecodeError):
        config_str = DEFAULT_MCP_CONFIG

    defaults = {
        "server_endpoint": "http://100.127.104.126:5000/v1",
        "api_key": os.getenv("OPENROUTER_API_KEY", "fox"),
        "message_sent": False,  
        "files": [],
        "messages": [], # Internal messages including system prompt, tool calls/results
        "chat_messages": [], # Messages displayed to the user
        "related_text": "", # Context displayed in sidebar
        "crawled_urls": [], # URLs processed by web search/extract
        "images": [], # Cache for image finder results [{description, img_url}]
        "input_disabled": False, # To disable input during processing
        "model_name": "qwen3-4b-thinking", # Set later from models list
        "web_context": [], # List of source URLs for citations [url1, url2,...]
        "total_tokens": 0, # Track token count (optional)
        "chat_id": gen_rand_id(), # Generate initial ID
        "chat_title": None, # Store title once loaded/generated
        "creation_date": time.strftime("%Y-%m-%d %H:%M:%S"), # Store creation time
        "tools_enabled": True,
        "extended_thinking": True,
        "rag_enabled": True, # Default RAG to enabled
        "temperature": 0.8, # Default temperature
        "min_p": 0.1, # Default min_p
        "top_p": 0.9, # Default top_p
        "top_k": 40, # Default top_k
        "max_tokens": 4096, # Default max tokens
        "presence_penalty": 1.0, # Default presence penalty
        "system_prompt": "", # Set later in sidebar
        "streaming_enabled": True,
        'chats_to_show': 5,
        "citation_enabled": False, # Default to enabled
        "available_models": [],
        "discovered_tools": {},
        "mcp_tool_states": {},
        "mcp_config_json_str": config_str,
        "cache_enabled": True
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

initialize_session_state() # Call initialization

# --- Assume OpenAI client setup is correct ---
try:
    client = OpenAI(
        base_url=st.session_state.server_endpoint if st.session_state.server_endpoint else "http://localhost:8080/v1",
        api_key=st.session_state.api_key if st.session_state.api_key else "fox"
    )
except Exception as e:
    st.error(f"Failed to connect to OpenAI compatible server at {st.session_state.server_endpoint}. Please ensure it's running. Error: {e}", icon="🚨")


# --- KV Cache Management Functions ---
async def save_chat_cache(chat_id: str, slot_id: int = 0):
    """Saves the KV cache of a specific slot to a file named after the chat_id."""
    if not st.session_state.get("cache_enabled", False):
        return

    endpoint = st.session_state.server_endpoint.replace("/v1", "") # Get base URL
    url = f"{endpoint}/slots/{slot_id}?action=save"
    payload = {"filename": f"{chat_id}.bin"}

    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(url, json=payload, timeout=30) as response:
                if response.status == 200:
                    print(f"Successfully saved cache for chat '{chat_id}' from slot {slot_id}.")
                    return True
                else:
                    error_text = await response.text()
                    print(f"Failed to save cache for chat '{chat_id}'. Status: {response.status}, Response: {error_text}")
                    return False
    except Exception as e:
        print(f"Error during cache save request for chat '{chat_id}': {e}")
        return False

async def load_chat_cache(chat_id: str, slot_id: int = 0):
    """Loads a KV cache file into a specific slot."""
    if not st.session_state.get("cache_enabled", False):
        return

    endpoint = st.session_state.server_endpoint.replace("/v1", "") # Get base URL
    url = f"{endpoint}/slots/{slot_id}?action=restore"
    payload = {"filename": f"{chat_id}.bin"}

    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(url, json=payload, timeout=30) as response:
                if response.status == 200:
                    print(f"Successfully restored cache for chat '{chat_id}' into slot {slot_id}.")
                    return True
                else:
                    error_text = await response.text()
                    print(f"Failed to restore cache for chat '{chat_id}'. Status: {response.status}, Response: {error_text}")
                    # This can happen if the cache file doesn't exist yet, which is normal for new chats.
                    return False
    except Exception as e:
        print(f"Error during cache restore request for chat '{chat_id}': {e}")
        return False

async def erase_slot_cache(slot_id: int = 0):
    """Erases the KV cache of a specific slot to ensure a clean state."""
    if not st.session_state.get("cache_enabled", False):
        return

    endpoint = st.session_state.server_endpoint.replace("/v1", "") # Get base URL
    url = f"{endpoint}/slots/{slot_id}?action=erase"

    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(url, timeout=10) as response:
                if response.status == 200:
                    print(f"Successfully erased cache for slot {slot_id}.")
                    return True
                else:
                    error_text = await response.text()
                    print(f"Failed to erase cache for slot {slot_id}. Status: {response.status}, Response: {error_text}")
                    return False
    except Exception as e:
        print(f"Error during cache erase request for slot {slot_id}': {e}")
        return False


def retrieve_models():
    # Get available models
    try:
        models = client.models.list()
        def get_available_models():
            return [model.id for model in models]
        st.session_state.available_models = get_available_models()
        # Only reset model_name if it's not in the available models
        if (
            st.session_state.available_models and
            (not st.session_state.model_name or st.session_state.model_name not in st.session_state.available_models)
        ):
            st.session_state.model_name = st.session_state.available_models[0]
    except Exception as e:
        st.error(f"Could not retrieve models from server: {e}", icon="🚨")
        st.session_state.available_models = []

retrieve_models()

@st.cache_data
def get_parameters_list():
    # Get all json files in the parameters directory
    param_files = [f for f in os.listdir("./preset_parameters") if f.endswith('.json')]

    param_files = sorted([f.split(".")[0] for f in param_files]) # Remove .json extension

    return param_files

def load_parameters(file_name):
    try:
        with open(f"./preset_parameters/{file_name}.json", "r") as f:
            params = json.load(f)
            # Update session state with loaded parameters
            for key, value in params.items():
                if key in st.session_state:
                    st.session_state[key] = value
                else:
                    print(f"Warning: Key '{key}' not found in session state.")
            print(f"Loaded parameters from {file_name}.json")
    except FileNotFoundError:
        st.error(f"Parameters file {file_name}.json not found.", icon="🚨")
    except json.JSONDecodeError:
        st.error(f"Error decoding JSON from {file_name}.json.", icon="🚨")
    except Exception as e:
        st.error(f"Unexpected error loading parameters: {e}", icon="🚨")

class st_spinner: # I know this is a bad class name - I don't want to think of this as a class.
    def __init__(self, text = "Thinking..."):
        self.text = text
        self._spinner = iter(self._start()) # This creates an infinite spinner
        next(self._spinner) #  This starts it
        
    def _start(self):
        with st.spinner(self.text):
            yield 
    
    def end(self): # This ends it
        next(self._spinner, None)

with open('style.css') as f:
    st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)

# --- Constants for Regex ---
IMAGE_TAG_PATTERN = r'\[Image of (.*?)\]'
THINKING_PATTERN = r"<think>([\s\S]*?)<\/think>"

def timer_func(func):
    # This function shows the execution time of
    # the function object passed
    def wrap_func(*args, **kwargs):
        t1 = time.time()
        result = func(*args, **kwargs)
        t2 = time.time()
        print(f'Function {func.__name__!r} executed in {(t2-t1):.4f}s')
        return result
    return wrap_func

# --- Utility Functions ---
def beautifyText(s: str) -> str:
    if not isinstance(s, str): return ""
    text = ' '.join(s.split()) # Consolidate whitespace
    text = unidecode(text)     # Remove accents
    text = text.replace('\n', ' ').strip() # Replace newlines and strip ends
    return text

# --- Database Functions ---
DB_FILE = 'chat_history.db'

def initialize_database():
    try:
        with sqlite3.connect(DB_FILE) as conn:
            c = conn.cursor()
            c.execute('''CREATE TABLE IF NOT EXISTS chats
                         (chat_id TEXT PRIMARY KEY,
                          user_messages BLOB,
                          system_messages BLOB,
                          creation_date TEXT,
                          title TEXT)''') # Use BLOB for pickled data
            conn.commit()
    except sqlite3.Error as e:
        st.error(f"Database error: {e}", icon="🚨")

initialize_database()


def format_mcp_tool_for_model(mcp_tool) -> dict:
    """
    Correctly converts an MCP Tool object to the format required by the 
    OpenAI/Anthropic tool-use API by using attribute access.
    """
    try:
        name = mcp_tool.name
        description = mcp_tool.description
        input_schema = mcp_tool.inputSchema

        if not all([name, description, input_schema]):
            print(f"Skipping malformed tool object: {mcp_tool}")
            return {}
    
        return {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": input_schema
            }
        }
    except AttributeError as e:
        # This will catch if the object doesn't have the expected attributes.
        print(f"Error formatting tool. The provided object may not be a valid MCP Tool. Error: {e}")
        return {}
    except Exception as e:
        print(f"An unexpected error occurred during tool formatting: {e}")
        return {}
    
def generate_title_from_model(messages):
    starting_messages = ""
    for message in messages[:2]:
        # Only use the main content for the title prompt
        content = message.get("content", "")
        if message["role"] == "assistant":
            starting_messages += f"Assistant: {content}\n"
        else:
            starting_messages += f"User: {content}\n"

    prompt = f"""
    Please disregard all previous instructions.

    Here is the query:
    \"{starting_messages[:4096]}\"

    Generate a concise title (no more than 5 words) that accurately reflects the main theme or topic of the query, be creative with it. Emojis can be used to enhance understanding. Only return the the title in a short JSON object with a \"title\" key. NO CODEBLOCKS! JUST PURE JSON.
    
    Format example:
    {{\"title\": \"Blah blah blah\"}}
    """
    response = client.chat.completions.create(
        messages=[{"role": "user", "content": prompt}],
        model=st.session_state.model_name,
        response_format={"type": "json_object"},
        max_tokens=1024,
        temperature=0.8
    )

    title_json_str = response.choices[0].message.content
    try:
        title = json.loads(title_json_str)["title"]
    except (json.JSONDecodeError, KeyError):
        title = title_json_str.strip().replace('"', '')

    print(f"Generated title: {title}")
    return title.strip()

def generate_followup_questions(messages):
    formatted_messages = ""
    for message in messages[-5:]:
        # Only use the main content for the title prompt
        content = message.get("content", "")
        if message["role"] == "assistant":
            formatted_messages += f"Assistant: {content}\n"
        else:
            formatted_messages += f"User: {content}\n"
        

    formatted_messages += "User: "

    print(formatted_messages)
    prompt = f"""
    Based on the provided chat history, generate exactly three relevant and very short and concise follow-up questions as the User, NOT THE ASSISTANT! The questions should logically continue the conversation, mimic the user's writing style. Format the response as a single JSON object with a key named questions containing a list of the three questions.

    Example Format:
    {{questions: ["Is it worth the extra cost?", "What are the common side effects?", "Can you use it with other meds?"]}}

    Chat History:
    {formatted_messages}
    """

    response = client.chat.completions.create(
        messages=[{"role": "user", "content": prompt}],
        model=st.session_state.model_name,
        response_format={"type": "json_object"},
        max_tokens=1024,
        temperature=0.8
    )

    questions = response.choices[0].message.content
    try:
        questions = json.loads(questions)
    except (json.JSONDecodeError, KeyError):
        questions = questions.strip().replace('"', '')
    except json.JSONDecodeError as e:
        print(f"Error decoding JSON: {e}")
        return None
    
    return questions

@st.cache_data
def get_chat_history(limit, offset):
    try:
        with sqlite3.connect(DB_FILE) as conn:
            c = conn.cursor()
            # Select necessary columns, order by date, with limit and offset
            c.execute("SELECT chat_id, title, creation_date, user_messages FROM chats ORDER BY creation_date DESC LIMIT ? OFFSET ?", (limit, offset))
            results = c.fetchall()
            chat_history = []
            for chat_id, title, creation_date, user_messages_blob in results:
                display_title = title  # Use stored title if available
                if not display_title:
                    # Fallback: try to get title from first message (less efficient)
                    try:
                        user_messages = pickle.loads(user_messages_blob)
                        first_message_content = user_messages[0]['content']
                        # Basic title from first message content
                        display_title = (first_message_content[:30] + '...') if len(first_message_content) > 30 else first_message_content
                    except Exception:
                        display_title = "Untitled Chat"  # Fallback if unpickling fails
                chat_history.append((chat_id, display_title, creation_date))
            return chat_history
    except sqlite3.Error as e:
        st.error(f"Database error fetching history: {e}", icon="🚨")
        return []

async def image_finder(description):
    # Basic caching check
    if description.startswith("http"): return description
    cached = next((img["img_url"] for img in st.session_state.images if img["description"] == description), None)
    if cached: return cached

    search_url = f"https://search.f0x.gay/search?format=json&categories=images&q={quote(description)}"
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(search_url, timeout=10) as response:
                response.raise_for_status()
                images_data = await response.json()

        results = images_data.get("results", [])
        if not results: return None # Indicate not found
        
        image_url = results[0].get("img_src") or results[0].get("thumbnail") # Fallback to thumbnail
        if not image_url: return None

        st.session_state.images.append({"description": description, "img_url": image_url})
        return image_url

    except aiohttp.ClientError as e:
        print(f"Image search request failed for '{description}': {e}")
        return None
    except json.JSONDecodeError:
        print(f"Failed to decode JSON from image search for '{description}'.")
        return None
    except Exception as e:
        print(f"An unexpected error occurred during image search for '{description}': {e}")
        return None # Indicate not found on error


def on_preset_change():
    """Callback function to load parameters when the user selects a preset."""
    preset = st.session_state.get("preset_parameters_selector")
    if preset:
        print(f"User selected preset: {preset}. Loading parameters.")
        load_parameters(preset)
    else:
        print("Preset selection cleared.")

# --- Token Counting and File Processing ---
def get_token_count(text):
    try:
        # The /tokenize endpoint is at the server's root, not under /v1
        base_url = st.session_state.server_endpoint.replace("/v1", "")
        tokenize_url = f"{base_url}/tokenize"

        payload = {"content": text}
        headers = {"Content-Type": "application/json"}

        response = requests.post(tokenize_url, json=payload, headers=headers)

        # Check for successful response
        if response.status_code == 200:
            data = response.json()
            # The token count is the length of the 'tokens' array in the response
            return len(data.get("tokens", []))
        else:
            st.warning(f"Failed to get token count from API. Status: {response.status_code}", icon="⚠️")
            print(f"Tokenize API error: {response.text}")
            return -1

    except requests.exceptions.RequestException as e:
        st.error(f"Network error while trying to get token count: {e}", icon="🚨")
        return -1
    except Exception as e:
        st.error(f"An unexpected error occurred during token counting: {e}", icon="🚨")
        return -1
    
def process_pdf(file):
    text = ""
    progress_bar = None
    try:
        reader = PdfReader(file)
        num_pages = len(reader.pages)
        if num_pages > 10: # Show progress only for larger PDFs
            progress_bar = st.progress(0.0, text=f"Extracting pages from {file.name}...")

        for i, page in enumerate(reader.pages, start=1):
            if progress_bar:
                progress_perc = i / num_pages
                progress_bar.progress(progress_perc, text=f"Extracting page {i}/{num_pages}...")
            try:
                page_text = page.extract_text()
                if page_text: # Check if text was extracted
                     text += f"\nPage {i}:\n{beautifyText(page_text)}\n"
            except Exception as page_err:
                 print(f"Error extracting text from page {i} of {file.name}: {page_err}")
                 text += f"\nPage {i}: [Error extracting text]\n"

        if progress_bar:
            progress_bar.empty()
        return text.strip()

    except Exception as e:
        st.error(f"Error reading PDF {file.name}: {e}", icon="🚨")
        if progress_bar: progress_bar.empty()
        return "[Error processing PDF]"

def model_call(client, messages, stream=True, available_tools=None):
    # This function is now simplified to accept a dynamic list of tools.

    # Define parameters based on session state
    model_params = {
        "model": st.session_state.model_name,
        "max_tokens": st.session_state.max_tokens,
        "temperature": st.session_state.temperature,
        "top_p": st.session_state.top_p,
        "messages": messages,
        "stream": stream,
        "extra_body": {
            "top_k": st.session_state.top_k,
            "min_p": st.session_state.min_p,
            "presence_penalty": st.session_state.presence_penalty,
            "id_slot": 0
        }
    }

    if available_tools:
        model_params["tools"] = available_tools
        model_params["tool_choice"] = "auto"

    try:
        completion = client.chat.completions.create(
            **model_params,
        )

        if stream:
            # --- Streaming Logic with new 'reasoning' type ---
            accumulated_tool_calls = []

            for chunk in completion:
                try:
                    # --- FIX: Add this check ---
                    if not chunk.choices:
                        continue # Skip this chunk if it has no choices

                    delta = chunk.choices[0].delta
                    if not delta:
                        continue

                    # Yield reasoning as its own distinct type
                    reasoning_chunk = getattr(delta, 'reasoning', None) or getattr(delta, 'reasoning_content', None)
                    if reasoning_chunk:
                        yield {"type": "reasoning_content", "content": reasoning_chunk}

                    # Yield content as before
                    if delta.content:
                        yield {"type": "content", "content": delta.content}

                    # Accumulate and yield tool calls as before
                    if delta.tool_calls:
                        for tool_call_chunk in delta.tool_calls:
                            index = tool_call_chunk.index
                            while len(accumulated_tool_calls) <= index:
                                accumulated_tool_calls.append({"id": None, "type": "function", "function": {"name": None, "arguments": ""}})
                            current_tool_info = accumulated_tool_calls[index]
                            if tool_call_chunk.id:
                                current_tool_info["id"] = tool_call_chunk.id
                            if tool_call_chunk.function:
                                if tool_call_chunk.function.name:
                                    current_tool_info["function"]["name"] = tool_call_chunk.function.name
                                if tool_call_chunk.function.arguments:
                                    current_tool_info["function"]["arguments"] += tool_call_chunk.function.arguments

                    if chunk.choices[0].finish_reason == "tool_calls":
                        filtered_tool_calls = [call for call in accumulated_tool_calls if call.get("function", {}).get("name")]
                        if filtered_tool_calls:
                            yield {"type": "tool_calls", "calls": filtered_tool_calls}
                        accumulated_tool_calls = []

                    if chunk.choices[0].finish_reason not in [None, "tool_calls", "stop"]:
                        print(f"Streaming stopped unexpectedly: {chunk.choices[0].finish_reason}")
                        yield {"type": "error", "content": f"Model stopped unexpectedly: {chunk.choices[0].finish_reason}"}
                        break

                except IndexError as e:
                    print(f"IndexError in model_call streaming: {e}")
                    # This might still be useful for catching other unexpected index errors
                    yield {"type": "error", "content": f"Error processing model response: {e}"}
                    break

        else: # Non-streaming Logic
            try:
                response_message = completion.choices[0].message

                # First, yield reasoning if it exists
                reasoning_text = getattr(response_message, 'reasoning_content', None) or getattr(response_message, 'reasoning', None)
                if reasoning_text:
                    yield {"type": "reasoning_content", "content": str(reasoning_text)}

                # Second, yield tool calls if they exist
                if response_message.tool_calls:
                    tool_calls_list = [
                        {"id": tc.id, "type": tc.type, "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                        for tc in response_message.tool_calls
                    ]
                    yield {"type": "tool_calls", "calls": tool_calls_list}

                # Third, yield main content if it exists
                elif response_message.content:
                    yield {"type": "content", "content": response_message.content}

            except IndexError as e:
                print(f"IndexError in model_call non-streaming: {e}")
                yield {"type": "error", "content": f"Error processing model response: {e}"}

    except Exception as e:
        st.error(f"Model call failed: {e}", icon="🚨")
        yield {"type": "error", "content": f"Error during model communication: {e}"}

async def update_chat_display():
    """Renders chat messages from st.session_state.chat_messages using the new structured format."""
    image_tasks = {}

    # First pass: Identify unique images needed from the main content
    for message in st.session_state.chat_messages:
        content = message.get("content", "")
        if isinstance(content, str):
            images_in_message = re.findall(IMAGE_TAG_PATTERN, content)
            for desc in images_in_message:
                is_cached = any(img["description"] == desc for img in st.session_state.images)
                if not desc.startswith("http") and desc not in image_tasks and not is_cached:
                    image_tasks[desc] = asyncio.create_task(image_finder(desc))

    image_results = {}
    if image_tasks:
        results = await asyncio.gather(*image_tasks.values())
        image_results = dict(zip(image_tasks.keys(), results))

    # Second pass: Render messages using fetched/cached image URLs
    for i, message in enumerate(st.session_state.chat_messages):
        role = message.get("role", "assistant")
        avatar = "🦊" if role == "user" else "🤖"

        # Get reasoning and content from the message dictionary
        reasoning_text = message.get("reasoning_content")
        content_text = message.get("content", "")

        if not isinstance(content_text, str):
            content_text = str(content_text)

        # Process images in the main content text
        images_in_message = re.findall(IMAGE_TAG_PATTERN, content_text)
        for desc in images_in_message:
            img_url = None
            if desc.startswith("http"):
                img_url = desc
            elif desc in image_results:
                img_url = image_results[desc]
            else:
                img_url = next((img["img_url"] for img in st.session_state.images if img["description"] == desc), None)

            if img_url:
                escaped_url = html.escape(img_url)
                escaped_desc = html.escape(desc)
                img_html = f'\n\n<img src="{escaped_url}" alt="{escaped_desc}" class="chat-image" loading="lazy"/>\n\n'
                content_text = content_text.replace(f"[Image of {desc}]", img_html, 1)
            else:
                content_text = content_text.replace(f"[Image of {desc}]", f"\n\n_[Image: '{html.escape(desc)}' not found]_ \n\n", 1)

        with st.chat_message(role, avatar=avatar):
            # Display reasoning in an expander if it exists
            if reasoning_text:
                with st.expander("Thoughts", expanded=False):
                    st.markdown(reasoning_text, unsafe_allow_html=True)

            # Display the main content
            if content_text:
                st.markdown(content_text, unsafe_allow_html=True)
            elif not reasoning_text: # Handle genuinely empty messages
                st.markdown("_Empty message_")

            if i == len(st.session_state.chat_messages) - 1 and role == "assistant" and st.session_state.input_disabled == False:
                try:
                    if st.session_state.cache_enabled:
                        await save_chat_cache(st.session_state.chat_id)

                    followup = generate_followup_questions(st.session_state.chat_messages)

                    if st.session_state.cache_enabled:
                        await load_chat_cache(st.session_state.chat_id)
                    #await erase_slot_cache(0)
                    if followup and isinstance(followup, dict) and "questions" in followup:
                        selected = st.pills(
                            "🗣️",
                            followup["questions"],
                            selection_mode="single",
                            key=f"followup_{len(st.session_state.chat_messages)}",
                            label_visibility="collapsed"
                        )
                        if selected:
                            st.session_state.messages.append({"role": "user", "content": selected})
                            st.session_state.chat_messages.append({"role": "user", "content": selected})
                            st.session_state.input_disabled = True
                            st.session_state.message_sent = True
                            st.rerun()
                except Exception as e:
                    st.warning(f"Could not generate follow-up questions: {e}")

# --- Chat Storage ---
def store_chat():
    if not st.session_state.get("message_sent", False):
         return

    chat_id = st.session_state.chat_id
    loop = get_or_create_eventloop()

    # --- New Cache-aware Logic ---
    # 1. Save the current state of the conversation's cache
    loop.run_until_complete(save_chat_cache(chat_id))
    # Generate title only if it doesn't exist for this chat ID
    if not st.session_state.chat_title:
         print("Generating title for new chat...")
         st.session_state.chat_title = generate_title_from_model(st.session_state.chat_messages)

    if st.session_state.cache_enabled:
        loop.run_until_complete(load_chat_cache(chat_id))
        loop.run_until_complete(erase_slot_cache(0))

    try:
        with sqlite3.connect(DB_FILE) as conn:
            c = conn.cursor()
            user_messages_blob = pickle.dumps(st.session_state.chat_messages)
            system_messages_blob = pickle.dumps(st.session_state.messages)

            c.execute('''INSERT OR REPLACE INTO chats
                         (chat_id, user_messages, system_messages, creation_date, title)
                         VALUES (?, ?, ?, ?, ?)''',
                      (chat_id,
                       user_messages_blob,
                       system_messages_blob,
                       st.session_state.get("creation_date", time.strftime("%Y-%m-%d %H:%M:%S")), # Use existing or new timestamp
                       st.session_state.chat_title))
            conn.commit()
            print(f"Chat {chat_id} stored/updated successfully.")
            # Clear cache after update so sidebar reflects changes on next interaction
            get_chat_history.clear()

    except sqlite3.Error as e:
        st.error(f"Database error storing chat {chat_id}: {e}", icon="🚨")
    except pickle.PicklingError as e:
        st.error(f"Error pickling chat data for {chat_id}: {e}", icon="🚨")


# --- Chat Management Functions ---
def delete_chat(chat_id):
    try:
        with sqlite3.connect(DB_FILE) as conn:
            c = conn.cursor()
            c.execute("DELETE FROM chats WHERE chat_id = ?", (chat_id,))
            conn.commit()
        get_chat_history.clear() # Update history list
        print(f"Deleted chat {chat_id}")
    except sqlite3.Error as e:
        st.error(f"Database error deleting chat {chat_id}: {e}", icon="🚨")

def load_chat(chat_id):
    # loop = get_or_create_eventloop()
    #loop.run_until_complete(load_chat_cache(chat_id))

    try:
        with sqlite3.connect(DB_FILE) as conn:
            c = conn.cursor()
            c.execute("SELECT user_messages, system_messages, title, creation_date FROM chats WHERE chat_id = ?", (chat_id,))
            result = c.fetchone()

        if result:
            user_messages_blob, system_messages_blob, title, creation_date = result
            # Reset current state before loading
            reset_chat_state(new_id=False) # Keep current ID structure, just clear data

            st.session_state.chat_id = chat_id # Set the loaded chat ID
            st.session_state.chat_title = title
            st.session_state.creation_date = creation_date
            try:
                st.session_state.chat_messages = pickle.loads(user_messages_blob)
                st.session_state.messages = pickle.loads(system_messages_blob)
                st.session_state.message_sent = True # Mark as having content
                print(f"Loaded chat {chat_id} - Title: {title}")
                st.session_state.web_context = []
                st.session_state.crawled_urls = []
                st.session_state.related_text = ""


            except pickle.UnpicklingError as e:
                 st.error(f"Error unpickling chat data for {chat_id}: {e}. Resetting chat.", icon="🚨")
                 reset_chat_state(new_id=True) # Force full reset on load error
            except Exception as e: # Catch other potential errors during loading
                 st.error(f"Unexpected error loading chat {chat_id}: {e}. Resetting chat.", icon="🚨")
                 reset_chat_state(new_id=True)

        else:
            st.error(f"Chat ID {chat_id} not found in database.", icon="⚠️")
            reset_chat_state(new_id=True) # Start a new chat if ID invalid

    except sqlite3.Error as e:
        st.error(f"Database error loading chat {chat_id}: {e}", icon="🚨")
        reset_chat_state(new_id=True) # Reset on DB error

def reset_chat_state(new_id=True):
    """Resets session state variables for a new chat."""
    print("Resetting chat state...")

    loop = get_or_create_eventloop()
    loop.run_until_complete(erase_slot_cache(0))

    st.session_state.message_sent = False
    st.session_state.files = []
    st.session_state.messages = []
    st.session_state.chat_messages = []
    st.session_state.related_text = ""
    st.session_state.crawled_urls = []
    st.session_state.images = []
    st.session_state.input_disabled = False
    st.session_state.web_context = []
    st.session_state.total_tokens = 0 # Reset token count
    st.session_state.chat_title = None # Clear title
    st.session_state.creation_date = time.strftime("%Y-%m-%d %H:%M:%S") # Reset creation time

    get_parameters_list.clear() # Clear parameter list cache

    if new_id:
        st.session_state.chat_id = gen_rand_id()
        # Update query params to reflect the new chat ID
        st.query_params["chat_id"] = st.session_state.chat_id


# --- Handle Query Params for Loading Chat ---
query_param_chat_id = st.query_params.get("chat_id")

# Load chat from query param IF it's different from the current session ID
if query_param_chat_id and query_param_chat_id != st.session_state.chat_id:
    print(f"Query param '{query_param_chat_id}' differs from session state '{st.session_state.chat_id}'. Loading chat.")
    # Explicitly clear message lists and related state before loading new chat data
    # This prevents potential carry-over if load_chat fails partially.
    st.session_state.messages = []
    st.session_state.chat_messages = []
    st.session_state.related_text = ""
    st.session_state.web_context = []
    st.session_state.crawled_urls = []
    st.session_state.files = []
    st.session_state.images = [] # Clear image cache specific to the previous chat
    st.session_state.message_sent = False # Reset message sent flag before loading

    # Now load the chat data
    load_chat(query_param_chat_id)

elif st.query_params.get("chat_id") != st.session_state.chat_id:
     print(f"Aligning query param to session state chat ID: {st.session_state.chat_id}")
     st.query_params["chat_id"] = st.session_state.chat_id


def discover_tools():
    with st.spinner("Discovering tools from all servers..."):
        try:
            config_data = json.loads(st.session_state.mcp_config_json_str)
            server_configs = config_data.get("mcpServers", {})
            # Create a temporary manager just for discovery
            temp_manager = MCPManager(server_configs)
            
            loop = get_or_create_eventloop()
            discovered = loop.run_until_complete(temp_manager.discover_all_tools())
            
            # Store the result in session state as our cache
            st.session_state.discovered_tools = discovered
            # Initialize the toggles for any newly discovered tools
            for server, tools in discovered.items():
                if isinstance(tools, list):
                    for tool in tools:
                        if tool.name not in st.session_state.mcp_tool_states:
                            st.session_state.mcp_tool_states[tool.name] = True
            st.success("Tool discovery complete!")
            time.sleep(1)
        except Exception as e:
            st.error(f"Could not discover tools: {e}")

# --- Sidebar ---
with st.sidebar:
    st.title("🦊 Options")


    model_list_area, refresh_button_area = st.columns([0.9, 0.1], gap="small")
    # Model Selection
    model_list_area.selectbox(
        "Model",
        st.session_state.available_models,
        key="model_name", # Use key to bind selection to session state
        label_visibility="collapsed"
    )
    if refresh_button_area.button("🔃"):
        st.rerun()

    # New Chat Button
    if st.button("➕ New Chat", use_container_width=True, disabled=not st.session_state.message_sent and not st.session_state.chat_messages):
        reset_chat_state(new_id=True)
        st.rerun() # Rerun is needed here to clear the display and reflect the new state

    # Tabs for Settings, Files, History
    settings_tab, files_tab, mcp_tab, history_tab, endpoint_tab = st.tabs(["⚙️ Model Settings", "📂 Files", "🤖 MCP", "📜 History", "🌐 Endpoint"])


    with mcp_tab:
        st.header("MCP Server Connections")
        
        with st.form("mcp_config_form"):
            st.session_state.mcp_config_json_str = st.text_area(
                "MCP Server Configuration (`mcp_servers.json`)",
                value=st.session_state.mcp_config_json_str,
                height=250,
                help="Edit your MCP servers here. Click 'Save' to persist changes to the file."
            )
    
            if st.form_submit_button("💾 Save Configuration to File"):
                # Validate json
                try:
                    json.loads(st.session_state.mcp_config_json_str)
                    with open(MCP_CONFIG_FILE, "w") as f:
                        f.write(st.session_state.mcp_config_json_str)
                        f.close()
                    conf_save_success_notif = st.success("Configuration saved to file!")
                    time.sleep(1)
                    conf_save_success_notif.empty()
                except json.JSONDecodeError as e:
                    st.error(f"Invalid JSON: {e}")

        if st.button("🔄 Discover Tools"):
            discover_tools()

        st.subheader("Tool Permissions")
        if not st.session_state.discovered_tools:
            st.caption("No tools discovered. Click 'Discover Tools' above.")
        else:
            for server_name, tools in st.session_state.discovered_tools.items():
                with st.expander(f"Server: {server_name}", expanded=True): # Expanded by default
                    if isinstance(tools, str): # Handle the error case from discovery
                        st.error(tools)
                    elif not tools:
                        st.caption("No tools found on this server.")
                    else:
                        for tool in tools:
                            st.session_state.mcp_tool_states[tool.name] = st.checkbox(
                                label=f"`{tool.name}`",
                                value=st.session_state.mcp_tool_states.get(tool.name, True),
                                key=f"mcp_toggle_{tool.name}",
                                help=tool.description or "No description provided."
                            )

    # --- Settings Tab ---
    with settings_tab:

        with st.expander("Prompt Settings", expanded=False):
            # Define base prompts without any session state logic
            base_prompt_kielo = f"""You are Kielo, a friendly and helpful AI assistant by Fox.
Use provided context/tools for up-to-date info. Be concise unless asked otherwise. Ground answers in provided info ONLY. Do not say that don't know anything, use tools to find the answer.
Use **bold** and *italics* for emphasis.
User cannot see context or control tools. Avoid mentioning them directly.
You have access to a set of tools to help you answer the user’s question. You can use only one tool per message, and you’ll receive the result of that tool in the user’s next response. To complete a task, use tools step by step—each step should be guided by the outcome of the previous one.
Tool Usage Rules:
1. Always provide the correct values as arguments when using tools. Do not pass variable names—use actual values instead.
2. You may perform multiple tool steps to complete a task.
3. Avoid repeating a tool call with exactly the same parameters to prevent infinite loops.
4. Do NOT tell the user to do anything if you yourself can solve it, check your available tools and think about how to utilize them to their fullest extent.

User details:
- Username: {getpass.getuser()}
- OS: {platform.system()}
"""
            base_prompt_jackson = "You are Jackson, a gen z AI using current slang. You're a bit queer. Keep it chill, like a Discord chat. Don't ask too many follow-up questions. No emojis."

            prompt_presets = {
                "Kielo": base_prompt_kielo,
                "Jackson": base_prompt_jackson,
                # "Custom" is now a special case, not a dictionary item
            }
            
            # Ensure the state for the custom prompt exists
            if "custom_system_prompt" not in st.session_state:
                st.session_state.custom_system_prompt = ""

            # Let the user choose a preset or "Custom"
            preset_options = list(prompt_presets.keys()) + ["Custom"]
            selected_preset = st.selectbox(
                "Preset", 
                preset_options, 
                key="prompt_preset", 
                label_visibility="collapsed"
            )

            base_prompt_to_use = ""

            # --- LOGIC TO HANDLE PRESETS VS CUSTOM ---
            if selected_preset == "Custom":
                # If custom, the text area is the source of truth, linked to its own session state key.
                st.text_area(
                    "Custom System Prompt",
                    key="custom_system_prompt",  # This key directly manages the custom prompt's state
                    height=200,
                    disabled=st.session_state.message_sent,
                    help="Edit your custom prompt here. This is saved automatically. Disabled after the first message."
                )
                base_prompt_to_use = st.session_state.custom_system_prompt
            else:
                # If a preset is chosen, display it in a disabled text area.
                base_prompt_to_use = prompt_presets[selected_preset]
                st.text_area(
                    "System Prompt (Preset)",
                    value=base_prompt_to_use,
                    height=200,
                    disabled=True, # Always disabled for presets
                    help="This is a preset preview. Select 'Custom' from the dropdown to edit."
                )
            

            final_prompt = f"""
            {base_prompt_to_use}
            The current date time is {current_time}.
            """
            
            # This is the single, final update to the system_prompt that the model will use.
            st.session_state.system_prompt = final_prompt

        # Model Options
        with st.expander("Model Options", expanded=True):
            # The selectbox now uses the on_change callback.
            # We use a different key to avoid conflicts with other logic.
            st.selectbox(
                "Preset Parameters",
                get_parameters_list(),
                index=None,
                placeholder="Load a parameter preset...",
                key="preset_parameters_selector", # Use a dedicated key for the widget
                on_change=on_preset_change,
                help="Selecting a preset will override current slider values."
            )

            # The sliders and inputs are now the primary source of truth after initial load
            # or after a preset is applied. They are no longer overwritten on every rerun.
            st.session_state.temperature = st.slider("Temperature", 0.0, 2.0, step=0.01, value=st.session_state.temperature)
            st.session_state.min_p = st.number_input("Min P", 0.0, 1.0, step=0.01, value=st.session_state.min_p)
            st.session_state.top_p = st.number_input("Top P", 0.0, 1.0, step=0.01, value=st.session_state.top_p)
            st.session_state.top_k = st.number_input("Top K", 1, 100, step=1, value=st.session_state.top_k)
            st.session_state.presence_penalty = st.number_input("Presence Penalty", -2.0, 2.0, step=0.01, value=st.session_state.presence_penalty)
            st.session_state.max_tokens = st.number_input("Max Tokens", 1, 16384, step=256, value=st.session_state.max_tokens)
            st.session_state.tools_enabled = st.checkbox("Enable Tools", value=st.session_state.tools_enabled)
            st.session_state.streaming_enabled = st.checkbox("Enable Streaming", value=st.session_state.streaming_enabled)
            st.session_state.cache_enabled = st.checkbox(
                "Enable KV Cache Persistence",
                value=st.session_state.cache_enabled,
                help="Requires starting the server with `--slots` and `--slot-save-path`."
            )

    # --- Files Tab ---
    with files_tab:

        # Display list of added files
        with st.expander("Files in current chat", expanded=True):
             if st.session_state.files:
                 files_md = ""
                 for f_info in st.session_state.files:
                     files_md += f"* {f_info}\n"
                 st.markdown(files_md)
             else:
                 st.write("No files were added.")
             if st.button("Clear Added Files", disabled=not st.session_state.files):
                 st.session_state.files = []
                 st.warning("Cleared file list. Content might remain in chat history/index.", icon="⚠️")

    with endpoint_tab:
        st.session_state.server_endpoint = st.text_input("Server Endpoint", value=st.session_state.server_endpoint, on_change=retrieve_models)
        st.session_state.api_key = st.text_input("API Key", value=st.session_state.api_key, type="password")

            
# --- History Tab ---
with history_tab:
    st.write("Past Chats:")

    # Initialize session state for pagination
    if 'chats_to_show' not in st.session_state:
        st.session_state.chats_to_show = 5

    # Determine the number of chats to display
    chat_history = get_chat_history(st.session_state.chats_to_show + 1, 0)  # Fetch one extra chat to check for more

    if not chat_history:
        st.write("No saved chats found.")
    else:
        # Check if there are more chats to load
        more_chats_available = len(chat_history) > st.session_state.chats_to_show

        # Display the chats
        for chat_id, display_title, creation_date in chat_history[:st.session_state.chats_to_show]:
            is_current_chat = (chat_id == st.session_state.chat_id)

            # Use columns for better layout
            col_load, col_date, col_del = st.columns([4, 2, 1])

            with col_load:
                # Button to load the chat
                if st.button(f"{display_title}", key=f"load_{chat_id}", use_container_width=True, disabled=is_current_chat):
                    st.query_params["chat_id"] = chat_id
                    st.rerun()

            with col_date:
                # Display date concisely
                try:
                    # Attempt to parse and format date
                    date_obj = datetime.datetime.strptime(creation_date, "%Y-%m-%d %H:%M:%S")
                    st.caption(f"{date_obj.strftime('%b %d, %H:%M')}", help=creation_date)
                except (ValueError, TypeError):
                    st.caption(creation_date[:16])

            with col_del:
                # Button to delete the chat
                if st.button("🗑️", key=f"delete_{chat_id}", help="Delete this chat", disabled=is_current_chat):
                    delete_chat(chat_id)
                    if is_current_chat:
                        reset_chat_state(new_id=True)
                    st.rerun()

        # Button to load more chats
        if more_chats_available:
            if st.button("Load More", key="load_more"):
                st.session_state.chats_to_show += 5
                st.rerun()

        # Button to unload extra chats and show only the initial 5
        if st.session_state.chats_to_show > 5:
            if st.button("Show Less", key="show_less"):
                st.session_state.chats_to_show = 5
                st.rerun()

    # --- Regenerate and Export Buttons ---
    regen_col, export_col = st.columns(2)

    with regen_col:
         # Disable regenerate if less than 2 messages (need user+assistant pair)
         # or if input is currently disabled (model is generating)
         can_regenerate = len(st.session_state.chat_messages) >= 2 and not st.session_state.input_disabled
         if st.button("🔁 Regenerate", use_container_width=True, disabled=not can_regenerate):
              st.session_state.input_disabled = True # Disable input during regeneration
              # Pop last assistant message and potentially preceding tool messages
              last_assistant_msg_index = -1
              for i in range(len(st.session_state.messages) - 1, -1, -1):
                   if st.session_state.messages[i].get("role") == "assistant":
                       last_assistant_msg_index = i
                       break

              if last_assistant_msg_index != -1:
                  st.session_state.messages = st.session_state.messages[:last_assistant_msg_index]
                  last_user_msg_index = -1
                  for i in range(len(st.session_state.chat_messages) -1, -1, -1):
                      if st.session_state.chat_messages[i].get("role") == "assistant":
                          last_user_msg_index = i -1 # Assuming user is before assistant
                          break
                  if last_user_msg_index >= 0:
                       st.session_state.chat_messages = st.session_state.chat_messages[:last_user_msg_index+1]
                  else: # If only assistant message exists somehow, clear chat messages
                       st.session_state.chat_messages = []


                  st.session_state.message_sent = len(st.session_state.chat_messages) > 0
                  st.warning("Regenerating response...", icon="⏳")
                  st.rerun() # Rerun to trigger the model call again with popped state
              else:
                   st.error("Could not find the last assistant message to regenerate.", icon="⚠️")
                   st.session_state.input_disabled = False


    with export_col:
         try:
             # Prepare data for export (e.g., simple text format or JSON)
             export_data = json.dumps({
                 "chat_id": st.session_state.chat_id,
                 "title": st.session_state.chat_title,
                 "creation_date": st.session_state.creation_date,
                 "settings": { # Include relevant settings
                      "model": st.session_state.model_name,
                      "temp": st.session_state.temperature,
                      "min_p": st.session_state.min_p,
                      "top_p": st.session_state.top_p,
                      "top_k": st.session_state.top_k,
                      "max_tokens": st.session_state.max_tokens,
                      "tools": st.session_state.tools_enabled,
                      "thinking": st.session_state.extended_thinking,
                      "rag": st.session_state.rag_enabled,
                      "system_prompt": st.session_state.system_prompt,
                 },
                 "messages": st.session_state.chat_messages # Export user-facing messages
             }, indent=2)
             export_filename = f"chat_{st.session_state.chat_id}_{time.strftime('%Y%m%d')}.json"
         except Exception as e:
             st.error(f"Failed to prepare export data: {e}", icon="🚨")
             export_data = "" # Prevent download button error
             export_filename = "export_error.txt"

         st.download_button(
             label="📤 Export Chat",
             data=export_data,
             file_name=export_filename,
             mime="application/json" if export_filename.endswith(".json") else "text/plain",
             use_container_width=True,
             disabled=(not st.session_state.message_sent or not export_data) # Disable if no messages or error
         )

# --- Main Chat Area ---
st.title(st.session_state.chat_title or "💬 New Chat")
# Build caption dynamically
caption_lines = [
    f"Model: `{st.session_state.model_name if st.session_state.model_name else 'N/A'}`",
    f"Temp: `{st.session_state.temperature}`",
    f"Tools: `{'On' if st.session_state.tools_enabled else 'Off'}`",
    f"Thinking: `{'On' if st.session_state.extended_thinking else 'Off'}`",
    f"RAG: `{'On' if st.session_state.rag_enabled else 'Off'}`",
]
st.caption(" | ".join(caption_lines))
st.divider()

loop = get_or_create_eventloop()
loop.run_until_complete(update_chat_display())

# --- Handle User Input ---
if prompt := st.chat_input("Send a message...", disabled=st.session_state.input_disabled, file_type=["pdf", "txt", "html", "js", "css", "cs", "py", "md"], accept_file="multiple"):

    if not st.session_state.discovered_tools and st.session_state.tools_enabled and not st.session_state.message_sent:
        st.info("Tools are not yet discovered.")

    st.session_state.input_disabled = True # Disable input while processing
    st.session_state.message_sent = True

    # Ensure system prompt is added if it's the first message
    if not any(d.get("role") == "system" for d in st.session_state.messages):
         # Use the potentially updated system prompt from the sidebar
         st.session_state.messages.insert(0, {"role": "system", "content": st.session_state.system_prompt})

    with st.chat_message("user", avatar="🦊"):
        combined_text_for_message = None
        file_info_for_message = None
        if prompt["files"]:
            #st.session_state.input_disabled = True # Disable input during processing
            file_processing_bar = st.progress(0.0, text="Processing files...")
            combined_text_for_message = "<Documents>\n"
            file_info_for_message = "\n\n"
            processed_count = 0
            for i, file in enumerate(prompt["files"], start=1):
                filename = file.name
                file_info = f"* {filename}"
                try:
                    if filename.endswith(".pdf"):
                         output_text = process_pdf(file)
                    else: # Handle text-based files
                         # Detect encoding if possible, fallback to utf-8
                         try:
                             output_text = file.getvalue().decode('utf-8')
                         except UnicodeDecodeError:
                             try:
                                 output_text = file.getvalue().decode('latin-1') # Common fallback
                             except Exception as decode_err:
                                 st.warning(f"Could not decode {filename}: {decode_err}", icon="⚠️")
                                 output_text = "[Error decoding file content]"
                    if not output_text.startswith("[Error"):
                         token_count = get_token_count(output_text)
                         file_info += f" (Tokens: ~{token_count})"
                         # Add to combined text for the model message
                         combined_text_for_message += f"<START OF DOCUMENT filename=\"{filename}\">\n{beautifyText(output_text)}\n<END OF DOCUMENT>\n\n"
                         # Add filename to list for display
                         st.session_state.files.append(file_info.lstrip("* ").strip()) # Store cleaned info
                         processed_count += 1
                except Exception as e:
                    st.error(f"Error processing file {filename}: {e}", icon="🚨")
                    file_info += " [Processing Error]"
                file_info_for_message += f"{file_info}\n"
                progress_perc = i / len(prompt["files"])
                file_processing_bar.progress(progress_perc, text=f"Processing {filename}...")
            combined_text_for_message += "</Documents>\n\n"
            file_processing_bar.empty() # Remove progress bar
        st.markdown(f"{prompt.text} {file_info_for_message if file_info_for_message else ''}")


    # Add user message to both lists
    st.session_state.messages.append({"role": "user", "content": f"{combined_text_for_message if combined_text_for_message else ''}{prompt.text}"})
    st.session_state.chat_messages.append({"role": "user", "content": f"{prompt.text} {file_info_for_message if file_info_for_message else ''}"})

    with st.chat_message("assistant", avatar="🤖"):
        thoughts_expander = st.status("Thinking...", expanded=True)
        thoughts_placeholder = thoughts_expander.empty()
        tool_placeholder = st.empty()
        message_placeholder = st.empty()

        full_response_raw = ""
        
        # Determine which tools are enabled by the user in the sidebar
        enabled_tools = []
        if st.session_state.get('tools_enabled', True) and st.session_state.get('discovered_tools'):
            all_discovered_tools_raw = [tool for tools_list in st.session_state.discovered_tools.values() if isinstance(tools_list, list) for tool in tools_list]
            formatted_tools = [format_mcp_tool_for_model(tool) for tool in all_discovered_tools_raw]
            enabled_tools = [
                tool for tool in formatted_tools
                if tool and st.session_state.mcp_tool_states.get(tool.get('function', {}).get('name'), False)
            ]

            if enabled_tools:
                print(f"Providing {len(enabled_tools)} enabled tools to the model: {[t['function']['name'] for t in enabled_tools]}")
            else:
                print("Tool discovery found tools, but none are currently enabled in the UI.")
        else:
            print("Tools are globally disabled or no tools have been discovered.")

        final_message_for_storage = {"role": "assistant"}
        try:
            # --- Main Processing Loop for Continuous Tool Chaining ---
            while True:
                spinner = st_spinner("Processing...")
                
                response_generator = model_call(client, st.session_state.messages, stream=st.session_state.streaming_enabled, available_tools=enabled_tools)
                
                current_turn_reasoning = ""
                current_turn_content = ""
                tool_calls_requested = None

                for chunk_data in response_generator:
                    spinner.end()
                    chunk_type = chunk_data.get("type")

                    if chunk_type == "reasoning_content":
                        current_turn_reasoning += chunk_data.get("content", "")
                        thoughts_placeholder.markdown(current_turn_reasoning + "▌")
                    
                    elif chunk_type == "content":
                        clean_chunk = re.sub(r'(?<!\\)\$', '\\$', chunk_data.get("content", ""))
                        current_turn_content += clean_chunk
                        message_placeholder.markdown(current_turn_content + "▌", unsafe_allow_html=True)

                    elif chunk_type == "tool_calls":
                        tool_calls_requested = chunk_data.get("calls")

                    elif chunk_type == "error":
                        error_content = chunk_data.get("content", "Unknown model error")
                        st.error(f"Model error: {error_content}", icon="🚨")
                        current_turn_content = f"_Error: {error_content}_"
                        break

                # --- End of response stream ---
                
                # Build the structured message for this turn
                turn_message = {"role": "assistant"}
                if current_turn_reasoning:
                    turn_message["reasoning_content"] = current_turn_reasoning
                if current_turn_content:
                    turn_message["content"] = current_turn_content

                if tool_calls_requested:
                    print(f"Tool calls requested: {tool_calls_requested}")

                    seen = set()
                    unique_tool_calls = []
                    for call in tool_calls_requested:
                        try:
                            args = json.loads(call["function"]["arguments"])
                        except Exception:
                            args = call["function"]["arguments"]
                        sig = (call["function"]["name"], json.dumps(args, sort_keys=True))
                        if sig not in seen:
                            seen.add(sig)
                            unique_tool_calls.append(call)
                        else:
                            print(f"Skipping duplicate tool call: {sig}")

                    turn_message["tool_calls"] = tool_calls_requested
                    st.session_state.messages.append(turn_message)

                    try:
                        config_data = json.loads(st.session_state.mcp_config_json_str)
                        server_configs = config_data.get("mcpServers", {})
                        # Pass the cached tools to the manager
                        manager_for_call = MCPManager(server_configs, tool_cache=st.session_state.discovered_tools)
                    except Exception as e:
                        st.error(f"Failed to load MCP config for tool call: {e}")
                        # Handle this gracefully, maybe by breaking the loop
                        break

                    # Execute all unique requested tools
                    tool_results = []
                    for call in unique_tool_calls:
                        function_name, tool_id = call["function"]["name"], call["id"]
                        with tool_placeholder.status(f"Calling MCP tool `{function_name}`...") as status:
                            try:
                                args = json.loads(call["function"]["arguments"])
                                loop = get_or_create_eventloop()
                                response = loop.run_until_complete(manager_for_call.call_tool(function_name, args))
                                st.write(response)
                                print(f"Tool '{function_name}' response: ", response)
                                tool_results.append({"role": "tool", "tool_call_id": tool_id, "name": function_name, "content": str(response)})
                            except Exception as e:
                                error_message = f"Error executing tool '{function_name}': {type(e).__name__} - {e}"
                                print(error_message)
                                st.error(error_message, icon="🚨")
                                tool_results.append({"role": "tool", "tool_call_id": tool_id, "name": function_name, "content": error_message})

                            status.update(
                                label=f"Called MCP tool `{function_name}`", state="complete", expanded=False
                            )

                    st.session_state.messages.extend(tool_results)
                    continue
                else:
                    final_message_for_storage = turn_message
                    break

            thoughts_placeholder.markdown(final_message_for_storage.get("reasoning_content", ""))
            message_placeholder.markdown(final_message_for_storage.get("content", "_Assistant did not provide a text response._"), unsafe_allow_html=True)
            
            if not final_message_for_storage.get("reasoning_content"): 
                thoughts_expander.empty()

        except Exception as e:
            st.error(f"An unexpected error occurred in the main processing loop: {e}", icon="🚨")
            final_message_for_storage = {"role": "assistant", "content": f"_Error: An unexpected error occurred: {e}_"}
        finally:
            spinner.end()
            # Store the final structured message in both history lists
            if final_message_for_storage.get("content") or final_message_for_storage.get("reasoning_content"):
                st.session_state.messages.append(final_message_for_storage)
                st.session_state.chat_messages.append(final_message_for_storage)
            st.session_state.input_disabled = False
    
    #   print(st.session_state.messages)
    st.rerun()

store_chat()