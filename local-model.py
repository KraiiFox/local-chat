import streamlit as st
import re
import time
import platform
import getpass
import asyncio
import torch
import aiohttp
import json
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

current_time = time.strftime("%Y-%m-%d %H:%M", time.localtime())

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
  "mcpServers": {
    "weather": {
      "command": "python",
      "args": [
        "/ABSOLUTE/PATH/TO/YOUR/weather.py"
      ]
    },
    "calculator": {
      "command": "python",
      "args": [
        "/ABSOLUTE/PATH/TO/YOUR/fastmcp_quickstart.py"
      ]
    }
  }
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
        "server_endpoint": "http://100.123.16.99:5000/v1",
        "api_key": "fox",
        "message_sent": False,
        "files": [],
        "messages": [], # Internal messages including system prompt, tool calls/results
        "chat_messages": [], # Messages displayed to the user
        "faiss_index": None,
        "related_text": "", # Context displayed in sidebar
        "crawled_urls": [], # URLs processed by web search/extract
        "images": [], # Cache for image finder results [{description, img_url}]
        "input_disabled": False, # To disable input during processing
        "model_name": "", # Set later from models list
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
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    if 'mcp_manager' not in st.session_state:
        try:
            with open(MCP_CONFIG_FILE, 'r') as f:
                config_data = json.load(f)
                server_configs = config_data.get("mcpServers", {})
                st.session_state.mcp_manager = MCPManager(server_configs)
                print("MCPManager initialized with server configs.")
        except Exception as e:
            st.session_state.mcp_manager = MCPManager({}) # Init empty on error
            st.error(f"Could not load {MCP_CONFIG_FILE}: {e}", icon="🚨")


initialize_session_state() # Call initialization

# --- Assume OpenAI client setup is correct ---
try:
    client = OpenAI(
        base_url=st.session_state.server_endpoint if st.session_state.server_endpoint else "http://localhost:8080/v1",
        api_key=st.session_state.api_key if st.session_state.api_key else "fox"
    )
except Exception as e:
    st.error(f"Failed to connect to OpenAI compatible server at {st.session_state.server_endpoint}. Please ensure it's running. Error: {e}", icon="🚨")


def retrieve_models():
    # Get available models
    try:
        models = client.models.list()
        def get_available_models():
            return [model.id for model in models]
        st.session_state.available_models = get_available_models()
        if not st.session_state.model_name and st.session_state.available_models:
            st.session_state.model_name = st.session_state.available_models[0] # Default to first model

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
        if message["role"] == "assistant":
            starting_messages += f"Assistant: {message['content']}\n"
        else:
            starting_messages += f"User: {message['content']}\n"

    prompt = f"""
    Please disregard all previous instructions.

    Here is the query:
    \"{starting_messages[:4096]}\"

    Generate a concise title (no more than 5 words) that accurately reflects the main theme or topic of the query. Emojis can be used to enhance understanding. Only return the the title in a short JSON object with a \"title\" key. NO CODEBLOCKS! JUST PURE JSON.
    
    Format example:
    {{\"title\": \"Blah blah blah\"}}

    Examples of titles:
    📉 Stock Market Trends
    🍪 Perfect Chocolate Chip Recipe
    Evolution of Music Streaming
    Remote Work Productivity Tips
    Artificial Intelligence in Healthcare
    🎮 Video Game Development Insights
    """
    #print(prompt)
    response = client.chat.completions.create(
        messages = [{
            "role": "user",
            "content": prompt
            }],
        model =st.session_state.model_name,
        response_format = {
          "type": "json_schema",
          "json_schema": {
            "name": "title",
            "strict": False,
            "schema": {
              "type": "object",
              "properties": {
                "title": {
                  "type": "string"
                }
              },
            "required": ["title"],
            "additionalProperties": False
            }
          } 
        },
        max_tokens=1024,
        temperature=0.8
    )

    #print(response)

    # Remove <think> and </think> tags from the response
    title = response.choices[0].message.content
    title = re.sub(THINKING_PATTERN, '', title, flags=re.DOTALL).strip()

    title = json.loads(title)["title"]

    print(f"Generated title: {title}")
    # Return the generated title
    return title.strip()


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
        encoding = tiktoken.get_encoding("o200k_base") # Or cl100k_base depending on model family
        count = len(encoding.encode(text))
        return count
    except Exception as e:
        print(f"Tiktoken error: {e}. Falling back to character count.")
        return len(text) # Fallback estimate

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

# --- Model Call ---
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
            # --- Streaming Logic ---
            accumulated_tool_calls = []

            for chunk in completion:
                delta = chunk.choices[0].delta

                if delta and delta.content:
                    yield {"type": "content", "content": delta.content}

                if delta and delta.tool_calls:
                    # Accumulate tool call information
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
                    print("Tool calls requested by model (stream):", accumulated_tool_calls)
                    yield {"type": "tool_calls", "calls": accumulated_tool_calls}
                    accumulated_tool_calls = [] # Reset

                if chunk.choices[0].finish_reason not in [None, "tool_calls", "stop"]:
                    print(f"Streaming stopped unexpectedly: {chunk.choices[0].finish_reason}")
                    yield {"type": "error", "content": f"Model stopped unexpectedly: {chunk.choices[0].finish_reason}"}
                    break

            if accumulated_tool_calls: # Handle potential trailing tool calls
                print("Tool calls detected at end of stream:", accumulated_tool_calls)
                yield {"type": "tool_calls", "calls": accumulated_tool_calls}

        else: # Non-streaming Logic
                    print(completion)
                    response_message = completion.choices[0].message

                    if response_message.tool_calls:
                        # Convert ToolCall objects to dictionaries to match streaming structure
                        tool_calls_list = [
                            {"id": tc.id, "type": tc.type, "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                            for tc in response_message.tool_calls
                        ]
                        print("Tool calls requested by model (non-stream):", tool_calls_list)

                        # FIX: Capture reasoning_content if it exists, to show thoughts, instead of the 'None' content.
                        tool_call_content = None
                        if hasattr(completion.choices[0].message, 'reasoning_content') and completion.choices[0].message.reasoning_content:
                            tool_call_content = f"<think>{completion.choices[0].message.reasoning_content}</think>"

                        yield {"type": "tool_calls", "calls": tool_calls_list, "content": tool_call_content}
                    elif response_message.content is not None: # Check for actual content
                        yield {"type": "content", "content": response_message.content}

    except Exception as e:
        st.error(f"Model call failed: {e}", icon="🚨")
        yield {"type": "error", "content": f"Error during model communication: {e}"}


# --- Chat Display Update ---
async def update_chat_display():
    """Renders the chat messages from st.session_state.chat_messages."""
    # Use st.container() for potentially better isolation if needed, but direct rendering is fine
    # chat_container = st.container() # Optional

    image_tasks = {} # Store image finder tasks {description: task}

    # First pass: Identify unique images needed
    for message in st.session_state.chat_messages:
        content = message.get("content", "")
        if isinstance(content, str): # Ensure content is string
            display_text = content.split("</think>")[-1].strip()
            images_in_message = re.findall(IMAGE_TAG_PATTERN, display_text)
            for desc in images_in_message:
                # Only create task if not already cached or pending
                is_cached = any(img["description"] == desc for img in st.session_state.images)
                if not desc.startswith("http") and desc not in image_tasks and not is_cached:
                    image_tasks[desc] = asyncio.create_task(image_finder(desc)) # Create tasks

    # Await all unique image lookups concurrently
    image_results = {}
    if image_tasks:
        print(f"Looking up {len(image_tasks)} images...")
        results = await asyncio.gather(*image_tasks.values())
        # Map results back to descriptions
        image_results = dict(zip(image_tasks.keys(), results))
        print("Image lookups complete.")

    # Second pass: Render messages using fetched/cached image URLs
    for message in st.session_state.chat_messages:
        role = message.get("role", "assistant") # Default to assistant if role missing
        content = message.get("content", "")
        avatar = "🦊" if role == "user" else "🤖"

        # Ensure content is a string before processing
        if not isinstance(content, str):
             content = str(content) # Convert non-string content

        # Process images using the fetched results
        thoughts, processed_final_response = content.split("</think>", 1) if "</think>" in content else (None, content)
        images_in_message = re.findall(IMAGE_TAG_PATTERN, processed_final_response)
        for desc in images_in_message:
            img_url = None
            if desc.startswith("http"):
                img_url = desc
            elif desc in image_results: # Use fetched result
                img_url = image_results[desc]
            else:
                 cached = next((img["img_url"] for img in st.session_state.images if img["description"] == desc), None)
                 img_url = cached

            if img_url:
                escaped_url = html.escape(img_url)
                escaped_desc = html.escape(desc)

                img_html = f'\n\n<img src="{escaped_url}" alt="{escaped_desc}" class="chat-image" loading="lazy"/>\n\n'
                
                processed_final_response = processed_final_response.replace(f"[Image of {desc}]", img_html, 1)
            else:
                processed_final_response = processed_final_response.replace(f"[Image of {desc}]", f"\n\n_[Image: '{html.escape(desc)}' not found]_ \n\n", 1)

        # print(thoughts)
        with st.chat_message(role, avatar=avatar):
             # Display thoughts in an expander if present
             if thoughts:
                 with st.expander("Thoughts", expanded=False):
                     # Join multiple thoughts with separators
                     st.markdown(thoughts, unsafe_allow_html=True) # Allow HTML in thoughts if needed

             # Display the main content (allow HTML for images)
             if processed_final_response:
                 st.markdown(processed_final_response, unsafe_allow_html=True)
             elif not thoughts: # Handle empty messages
                 st.markdown("_Empty message_")


# --- Chat Storage ---
def store_chat():
    if not st.session_state.get("message_sent", False):
         return # Don't store if no messages were sent in this session yet

    chat_id = st.session_state.chat_id
    # Generate title only if it doesn't exist for this chat ID
    if not st.session_state.chat_title:
         print("Generating title for new chat...")
         st.session_state.chat_title = generate_title_from_model(st.session_state.chat_messages)

    try:
        with sqlite3.connect(DB_FILE) as conn:
            c = conn.cursor()
            # Serialize data using pickle
            # Use protocol 4 for better compatibility if needed, default is usually fine
            user_messages_blob = pickle.dumps(st.session_state.chat_messages)
            system_messages_blob = pickle.dumps(st.session_state.messages)

            # Use INSERT OR REPLACE (UPSERT)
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
                # Recalculate context/URLs from loaded messages if needed (complex)
                # For simplicity, we assume context resets on load.
                # Or, you could store web_context/crawled_urls with the chat.
                st.session_state.web_context = []
                st.session_state.crawled_urls = []
                st.session_state.related_text = ""
                # FAISS index is usually not saved/loaded per chat, but rebuilt if needed.
                if st.session_state.faiss_index:
                     st.session_state.faiss_index.delete_index()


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
    st.session_state.message_sent = False
    st.session_state.files = []
    st.session_state.messages = []
    st.session_state.chat_messages = []
    # Don't delete the FAISS *object*, just its content
    if st.session_state.faiss_index:
        st.session_state.faiss_index.delete_index()
    st.session_state.faiss_index = None
    # FAISS index object (`st.session_state.faiss_index`) persists as it's a cached resource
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


# --- Sidebar ---
with st.sidebar:
    st.title("🦊 Options")


    model_list_area, refresh_button_area = st.columns([0.9, 0.1], gap="small")
    # Model Selection
    model_list_area.selectbox(
        "Model",
        st.session_state.available_models,
        index=st.session_state.available_models.index(st.session_state.model_name) if st.session_state.model_name in st.session_state.available_models else 0,
        key="model_name", # Use key to bind selection to session state
        # disabled=st.session_state.input_disabled, # Maybe disable only during model call?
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
        
        with st.expander("Edit MCP Server Configuration"):
            st.session_state.mcp_config_json_str = st.text_area(
                "MCP Server Configuration (`mcp_servers.json`)",
                value=st.session_state.mcp_config_json_str,
                height=250,
                help="Edit your MCP servers here. Click 'Save' to persist changes to the file."
            )
        
            if st.button("💾 Save Configuration to File"):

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




        if st.button("🔄 Reload"):
            try:
                config_data = json.loads(st.session_state.mcp_config_json_str)
                server_configs = config_data.get("mcpServers", {})
                # Re-initialize the manager with the new configs
                st.session_state.mcp_manager = MCPManager(server_configs)
                st.session_state.discovered_tools = {}
                reload_success_notif = st.success("MCP configuration reloaded!")
                time.sleep(1)
                reload_success_notif.empty()
                print("MCPManager re-initialized.")
            except Exception as e:
                st.error(f"Could not reload config: Invalid JSON or other error. {e}")



        # --- Display the Toggles for Discovered Tools ---
       # print("Discovered tools: ", st.session_state.discovered_tools)

        # Check if empty or not
        if st.session_state.discovered_tools == {}:
            with st.spinner("Discovering tools from all servers..."):
                loop = get_or_create_eventloop()
                discovered = loop.run_until_complete(st.session_state.mcp_manager.discover_all_tools())
                st.session_state.discovered_tools = discovered

                for server, tools in discovered.items():
                    if isinstance(tools, list): # Check if discovery was successful
                        for tool in tools:
                            if tool.name not in st.session_state.mcp_tool_states:
                                st.session_state.mcp_tool_states[tool.name] = True
                tool_discovery_success_notif = st.success("Tool discovery complete!")
                time.sleep(1)
                tool_discovery_success_notif.empty()
                # A rerun happens automatically when session_state is modified

        st.subheader("Tool Permissions")
        for server_name, tools in st.session_state.discovered_tools.items():
            with st.expander(f"Server: {server_name}", expanded=False):
                st.markdown(f"**Server: `{server_name}`**")
                if isinstance(tools, str): # Handle the error case
                    st.error(tools)
                elif not tools:
                    st.caption("No tools found on this server.")
                else:
                    for tool in tools:
                        # The checkbox directly reads from and writes to our state dictionary
                        st.session_state.mcp_tool_states[tool.name] = st.checkbox(
                            label=f"`{tool.name}`",
                            value=st.session_state.mcp_tool_states.get(tool.name, True),
                            key=f"mcp_toggle_{tool.name}", # Unique key for the widget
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

# --- Display Existing Chat Messages ---
# Use the async function to render the chat history *before* the input field
# This ensures history is shown even if the script reruns for other reasons.
loop = get_or_create_eventloop()
loop.run_until_complete(update_chat_display())

# --- Handle User Input ---
if prompt := st.chat_input("Send a message...", disabled=st.session_state.input_disabled, file_type=["pdf", "txt", "html", "js", "css", "cs", "py", "md"], accept_file="multiple"):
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
        thoughts_expander = st.expander("Thinking...", expanded=True)
        thoughts_placeholder = thoughts_expander.empty()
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

        try:
            # --- Main Processing Loop for Continuous Tool Chaining ---
            while True:
                spinner = st_spinner("Processing...")
                
                # Call the model with the current message history and available tools
                response_generator = model_call(client, st.session_state.messages, stream=st.session_state.streaming_enabled, available_tools=enabled_tools)
                
                # Variables to hold the state for the current turn in the loop
                current_turn_content = ""
                tool_calls_requested = None

                # Process the streaming response from the model
                for chunk_data in response_generator:
                    spinner.end() # Stop the spinner as soon as the first chunk arrives
                    chunk_type = chunk_data.get("type")
                    
                    if chunk_type == "content":
                        chunk_content = chunk_data.get("content", "")
                        clean_chunk = re.sub(r'(?<!\\)\$', '\\$', chunk_content)
                        current_turn_content += clean_chunk
                        
                        # Update the UI with the streaming content
                        if "</think>" not in current_turn_content:
                            thoughts_placeholder.markdown(current_turn_content)
                        else:
                            display_text = current_turn_content.split("</think>")[-1].strip()
                            message_placeholder.markdown(display_text + "▌", unsafe_allow_html=True)

                    elif chunk_type == "tool_calls":
                        # If the model requests a tool, store the request details
                        tool_calls_requested = chunk_data.get("calls")
                        # The model might also provide "thoughts" alongside the tool call
                        chunk_content = chunk_data.get("content")
                        if chunk_content:
                            current_turn_content += chunk_content

                    elif chunk_type == "error":
                        error_content = chunk_data.get("content", "Unknown model error")
                        st.error(f"Model error: {error_content}", icon="🚨")
                        current_turn_content = f"_Error: {error_content}_"
                        tool_calls_requested = None # Prevent tool execution on error
                        break # Exit the inner for-loop

                # --- End of response stream ---
                # Decide the next action based on whether tools were requested

                if tool_calls_requested:
                    # The model wants to use one or more tools
                    print(f"Tool calls requested: {tool_calls_requested}")

                    # Deduplicate tool calls by function name and arguments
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

                    # Append the assistant's request to the internal     history
                    assistant_message_with_tool_call = {
                        "role": "assistant",
                        "content": current_turn_content, # This may contain <think>...</think> tags
                        "tool_calls": unique_tool_calls
                    }
                    st.session_state.messages.append(assistant_message_with_tool_call)

                    # Execute all unique requested tools
                    tool_results = []
                    for call in unique_tool_calls:
                        function_name, tool_id = call["function"]["name"], call["id"]
                        with st.spinner(f"Calling MCP tool `{function_name}`..."):
                            try:
                                args = json.loads(call["function"]["arguments"])
                                loop = get_or_create_eventloop()
                                response = loop.run_until_complete(st.session_state.mcp_manager.call_tool(function_name, args))
                                print(f"Tool '{function_name}' response: ", response)
                                tool_results.append({"role": "tool", "tool_call_id": tool_id, "name": function_name, "content": str(response)})
                            except Exception as e:
                                error_message = f"Error executing tool '{function_name}': {type(e).__name__} - {e}"
                                print(error_message)
                                st.error(error_message, icon="🚨")
                                tool_results.append({"role": "tool", "tool_call_id": tool_id, "name": function_name, "content": error_message})

                    # Add all tool results to the history
                    st.session_state.messages.extend(tool_results)
                    # ...existing code...
                    # Continue the 'while True' loop to call the model again with the new tool results
                    continue
                
                else:
                    # The model has provided its final answer (no more tool calls)
                    full_response_raw = current_turn_content
                    break # Exit the 'while True' loop to finalize the response

            # --- Finalize Display and Storage ---
            final_thoughts, final_display_text = full_response_raw.split("</think>", 1) if "</think>" in full_response_raw else (None, full_response_raw)
            message_placeholder.markdown(final_display_text or "_Assistant did not provide a text response._", unsafe_allow_html=True)

            if final_thoughts: 
                thoughts_placeholder.markdown(final_thoughts, unsafe_allow_html=True)
            else: 
                thoughts_expander.empty()

        except Exception as e:
            st.error(f"An unexpected error occurred in the main processing loop: {e}", icon="🚨")
            full_response_raw = f"_Error: An unexpected error occurred: {e}_"
        finally:
            spinner.end() # Ensure spinner is always closed
            # Store the final, complete message from the assistant
            if full_response_raw:
                st.session_state.messages.append({"role": "assistant", "content": full_response_raw})
            st.session_state.chat_messages.append({"role": "assistant", "content": full_response_raw})
            st.session_state.input_disabled = False
    
    # print(st.session_state.messages)
    st.rerun()

# Ensure chat is stored at the end of the script run if messages were sent
# This catches cases where the script ends without going through the input loop again
# (e.g., after file upload, state reset, etc.)
store_chat()