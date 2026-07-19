# 🎬 VidQuery

<p>
  <img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Flask-000000?style=flat-square&logo=flask&logoColor=white" alt="Flask">
  <img src="https://img.shields.io/badge/LangChain-1C3C3C?style=flat-square&logo=chainlink&logoColor=white" alt="LangChain">
  <img src="https://img.shields.io/badge/ChromaDB-FF6F00?style=flat-square&logo=databricks&logoColor=white" alt="ChromaDB">
  <img src="https://img.shields.io/badge/Whisper-412991?style=flat-square&logo=openai&logoColor=white" alt="Whisper">
  <img src="https://img.shields.io/badge/Gemini-4285F4?style=flat-square&logo=googlegemini&logoColor=white" alt="Gemini">
</p>

## 📌 Summary
VidQuery is an AI-powered YouTube video analysis and question-answering application that allows users to paste a YouTube URL, automatically transcribe the video's audio, generate a structured AI summary, and ask questions about the video's content using Retrieval-Augmented Generation (RAG).

Instead of watching an entire video to find specific information, VidQuery lets you summarize it and chat with its content.

## ✨ Key Features

* **YouTube URL Processing**: Simply paste a YouTube video URL and VidQuery automatically extracts the audio for AI processing.

* **AI-Powered Transcription**: Uses OpenAI Whisper to convert spoken video content into accurate, searchable text.

* **Intelligent Video Summarization**: Gemini analyzes the transcript and generates a structured summary containing the video overview, key concepts, important points, conclusions, takeaways, and relevant details.

* **Smart Chunking & Vectorization**: Large transcripts are automatically divided into manageable chunks and converted into semantic vector embeddings.

* **Retrieval-Augmented Generation (RAG)**: Retrieves the most relevant sections of the transcript before generating answers, keeping responses grounded in the actual video content.

* **Interactive Video Chat**: Users can ask natural-language questions about the video and receive context-aware answers based specifically on what was discussed.

* **Semantic Search with MMR Retrieval**: Uses Maximal Marginal Relevance retrieval to find relevant and diverse transcript sections while reducing redundant context.

* **Temporary Audio Processing**: Downloaded audio is stored only temporarily during transcription and automatically removed after processing.

* **Modern UI/UX**: Clean and intuitive web interface designed for quickly analyzing videos and interacting with their content.

## 🛠️ Tech Stack

**Frontend:**

* HTML5 / CSS3 / JavaScript (Vanilla)
* Jinja2 (Templating)
* Responsive Custom UI

**Backend:**

* **Flask**: Web server, routing, and application logic.
* **Flask-WTF**: Secure form handling and YouTube URL submission.
* **WTForms**: URL input and form validation.

**AI & Machine Learning (RAG Pipeline):**

* **OpenAI Whisper**: Converts video audio into text transcripts.
* **Google Gemini 2.5 Flash**: Generates structured video summaries and context-grounded answers.
* **LangChain**: Orchestration framework for LLM prompts, text splitting, embeddings, retrieval, and RAG.
* **ChromaDB**: Vector database used to store and retrieve transcript embeddings.
* **HuggingFace (`sentence-transformers/all-MiniLM-L6-v2`)**: Open-source embedding model used to convert transcript chunks into searchable vectors.
* **RecursiveCharacterTextSplitter**: Splits large video transcripts into smaller overlapping chunks for efficient retrieval.

**Video & Audio Processing:**

* **yt-dlp**: Extracts audio from YouTube videos for processing.
* **FFmpeg**: Handles audio extraction, conversion, and preprocessing for Whisper.
* **Python `tempfile`**: Temporarily stores audio during transcription and automatically removes it after processing.

## 📁 Project Structure

```text
VidQuery/
│
├── templates/                       # Frontend UI
│   └── index.html                   # YouTube URL input, summary, and RAG chat interface
├── main.py                          # Flask server, Whisper transcription & RAG pipeline
├── requirement.txt                  # Complete list of PIP dependencies
├── .env                             # Environment variables (API Keys, Secret Keys)
└── README.md                        # Project documentation
```

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/VidQuery.git
cd VidQuery
```

### 2. Install Dependencies

Make sure you have **Python 3.10+** installed.

Install the required Python libraries:

```bash
pip install -r requirement.txt
```

### 3. Install FFmpeg

VidQuery requires **FFmpeg** for audio processing and Whisper transcription.

On Windows using Winget:

```bash
winget install Gyan.FFmpeg
```

Restart your terminal after installation and verify FFmpeg:

```bash
ffmpeg -version
```

### 4. Setup Environment Variables

Create a `.env` file in the root directory and add your API keys:

```env
GOOGLE_API_KEY=your_google_gemini_api_key
SECRET_KEY=your_flask_secret_key
```

Make sure `.env` is included in your `.gitignore` file and never pushed to GitHub.

### 5. Run the Application

Start the Flask web server:

```bash
python main.py
```

### 6. Analyze a Video

Open your browser and navigate to:

```text
http://127.0.0.1:5000/
```

Paste a YouTube video URL and let VidQuery:

```text
YouTube URL
     ↓
Audio Extraction
     ↓
Whisper Transcription
     ↓
AI Video Summary
     ↓
Transcript Chunking
     ↓
Vector Embeddings
     ↓
ChromaDB
     ↓
RAG Retrieval
     ↓
Chat With The Video
```

Once the video has been processed, ask questions about its content directly through the built-in AI chatbot.

## 🧠 How the RAG Pipeline Works

When a YouTube video is processed, VidQuery first extracts and transcribes its spoken content using Whisper.

The transcript is then split into smaller overlapping chunks using LangChain's `RecursiveCharacterTextSplitter`.

Each chunk is converted into a semantic vector using the HuggingFace `sentence-transformers/all-MiniLM-L6-v2` embedding model and stored inside ChromaDB.

When the user asks a question:

```text
User Question
      ↓
Semantic Search
      ↓
MMR Retriever
      ↓
Relevant Transcript Chunks
      ↓
Context + Question
      ↓
Gemini
      ↓
Grounded Answer
```

The retriever searches the vector database for transcript sections that are semantically related to the user's question.

Only the most relevant context is provided to the LLM, allowing VidQuery to generate answers based specifically on information discussed in the video rather than relying entirely on the model's general knowledge.

## 🔒 Temporary Audio Handling

VidQuery does not permanently store downloaded YouTube audio.

Audio is temporarily downloaded and processed using Python's `TemporaryDirectory`:

```text
YouTube Video
      ↓
Temporary Audio File
      ↓
FFmpeg
      ↓
Whisper Transcription
      ↓
Transcript Generated
      ↓
Temporary Audio Automatically Deleted
```

This prevents downloaded video/audio files from continuously accumulating on the system after processing.


## ⚠️ Usage Notice

VidQuery is designed for educational, research, and authorized content analysis purposes.

Users should only process content they have the right or permission to access and analyze. YouTube content access and processing should comply with applicable copyright requirements and platform terms.

# 🤝 Contributing

Contributions, suggestions, and feature requests are welcome.

Feel free to fork the repository, open issues, and submit pull requests to improve VidQuery.

---

© 2026 Kunal Singh
