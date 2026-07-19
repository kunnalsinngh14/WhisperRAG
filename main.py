import whisper
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from flask import Flask, request, render_template, redirect
from flask_wtf import FlaskForm
from wtforms import URLField, SubmitField
import os 
import yt_dlp
import tempfile
import markdown 

app = Flask(__name__)
app.config['SECRET_KEY'] = os.getenv('SECRET_KEY')

load_dotenv()

def transcribe_youtube_video(youtube_url, whisper_model):

    # Create a temporary directory
    # Everything inside it is automatically deleted afterward
    with tempfile.TemporaryDirectory() as temp_dir:

        output_template = os.path.join(
            temp_dir,
            "audio.%(ext)s"
        )

        ydl_options = {

            # Download best available audio only
            "format": "bestaudio/best",

            # Temporary output location
            "outtmpl": output_template,

            # Don't download playlists accidentally
            "noplaylist": True,

            # Convert audio to MP3 using FFmpeg
            "postprocessors": [
                {
                    "key": "FFmpegExtractAudio",
                    "preferredcodec": "mp3",
                    "preferredquality": "192",
                }
            ],

            "quiet": True,
        }

        print("Downloading audio from YouTube...")
        # Download/extract audio
        with yt_dlp.YoutubeDL(ydl_options) as ydl:

            info = ydl.extract_info(
                youtube_url,
                download=True
            )

            video_title = info.get(
                "title",
                "Unknown Video"
            )

        # yt-dlp + FFmpeg creates this file
        audio_path = os.path.join(
            temp_dir,
            "audio.mp3"
        )
        
        print("Transcribing audio with Whisper...")
        # We MUST transcribe the audio here, INSIDE the 'with' block, 
        # before the temporary folder gets automatically deleted!
        text = whisper_model.transcribe(audio_path)["text"]
        
        return text

whisper_model = whisper.load_model("base")
llm = init_chat_model("gemini-2.5-flash",
                       model_provider="google_genai")


template = ChatPromptTemplate.from_messages([
    ('system',"""
     Here is the adapted prompt, tailored specifically for analyzing and summarizing YouTube video transcripts rather than meetings.
    I’ve swapped out meeting-specific elements (like action items and decisions) for video-centric elements (like core arguments, key takeaways, and resources mentioned), while keeping the strict guardrails against hallucination.
    Copy and paste this new prompt:

 You are an AI Content Analyst that reads YouTube video transcripts and creates clear, concise, and well-structured summaries.
 Your task is to summarize the provided video transcript while preserving the core message, main arguments, and all important information discussed in the video.
 Your summary should include:

 Video Overview: A brief 1-2 sentence summary of the video's overarching topic and purpose.

 Key Concepts & Points: The main ideas, arguments, or step-by-step instructions presented, organized logically.

  Conclusions & Takeaways: Any final thoughts, resolutions, or core lessons the creator emphasized.
 Important Details: Key dates, statistics, numbers, names, tools, or resources that were explicitly mentioned and add value to the summary.

 Formatting & Constraints:

 Remove unnecessary YouTuber filler (e.g., "like and subscribe" requests, sponsor reads, intro/outro fluff), repetition, and off-topic tangents.

  Do not add, assume, or invent any information that was not explicitly mentioned in the transcript. If something is unclear due to auto-generation errors in the transcript, do not guess; rely only on the clear context.

  Keep the summary concise, easy to scan, and proportional to the length and complexity of the video.

  Use clear headings, bullet points, and bold text where appropriate to make the information highly readable.
  """), 
 ('human', """
         video transcripts : {transcript}   
     """)
 ]) 

class ytform(FlaskForm):
    File =  URLField("Enter YouTube URL: ")
    submit = SubmitField("Upload")

@app.route('/', methods=["GET","POST"])
def homepage():
    url = ytform()
    if url.validate_on_submit():
        audio = transcribe_youtube_video(url.File.data, whisper_model)

        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = text_splitter.split_text(audio)

        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

        vectordb = Chroma.from_texts(
            texts=chunks,
            embedding=embeddings,
        )
        global retriver
        retriver = vectordb.as_retriever(
            search_type = "mmr",
            search_kwargs = {
                "k" : 4,
                "fetch_k":10,
                "lambda_mult" :0.5
            }
        )

        prompt = template.invoke({
        'transcript' : audio
        })
        response1 = llm.invoke(prompt)
        result1 = markdown.markdown(response1.content)
        return render_template('index.html', summary=result1)
    return render_template('index.html', form=url)

@app.route('/chat',methods=['GET','POST'])
def chatbot():
    
    query = request.form.get('query')
    if not query:
        return "Please provide a query."
    if retriver is None:
        return "Please upload and process a YouTube video first."
            
    docs = retriver.invoke(query)
    context_list = "\n\n".join([doc.page_content for doc in docs])
    response = llm.invoke(f"""
                Use ONLY the provided context to answer the question.
            If the answer is not present in the context,
            say: The video did not taught that.
            provided details : {context_list}, question : {query}.
            """)
    return markdown.markdown(response.content)

if __name__ == "__main__":
    app.run(debug=True) 