import sqlite3
import pickle
import json

class ChatDatabase:
    def __init__(self, db_path="data/chat_history.db"):
        self.db_path = db_path
        self._initialize_database()

    def _initialize_database(self):
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute('''CREATE TABLE IF NOT EXISTS chats
                     (chat_id TEXT PRIMARY KEY, user_messages BLOB, system_messages BLOB, creation_date TEXT, title TEXT)''')
        conn.commit()
        conn.close()

    def get_chat_history(self):
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()

        c.execute("SELECT chat_id, user_messages, creation_date, title FROM chats ORDER BY creation_date DESC; ")   
        results = c.fetchall()

        chat_history = []
        for chat_id, user_messages, creation_date, title in results:
            if title:
                chat_history.append((chat_id, title, creation_date))
            else:
                first_message = json.loads(user_messages)[0]['content']
                chat_history.append((chat_id, first_message, creation_date))
    
        conn.close()
        return chat_history

    def save_chat(self, chat_id, user_messages, system_messages):
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        user_messages_blob = pickle.dumps(user_messages)
        system_messages_blob = pickle.dumps(system_messages)
        c.execute('''INSERT INTO chats (chat_id, user_messages, system_messages, creation_date)
                     VALUES (?, ?, ?, datetime('now'))''', (chat_id, user_messages_blob, system_messages_blob))
        conn.commit()
        conn.close()

    def load_chat(self, chat_id):
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute("SELECT user_messages, system_messages FROM chats WHERE chat_id = ?", (chat_id,))
        result = c.fetchone()
        conn.close()

        if result:
            return pickle.loads(result[0]), pickle.loads(result[1])
        return [], []

    def delete_chat(self, chat_id):
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute("DELETE FROM chats WHERE chat_id = ?", (chat_id,))
        conn.commit()
        conn.close()