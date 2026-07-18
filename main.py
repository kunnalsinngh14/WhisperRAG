import whisper
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()
whisper_model = whisper.load_model("base")
llm = init_chat_model("gemini-2.5-flash",
                       model_provider="google_genai")

text = whisper_model.transcribe("download.mp3")

text_splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20)
chunks = text_splitter.split_text(text)

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

vectordb = Chroma.from_documents(
    documents="chunks",
    embedding=embeddings,
    persist_directory="./chroma_langchain_db",  # Where to save data locally
)

retriver = vectordb.as_retriever(
    search_type = "mmr",
    search_kwargs = {
        "k" : 4,
        "fetch_k":10,
        "lambda_mult" :0.5
    }
)

template = ChatPromptTemplate.from_messages([
    ('system',"""
     You are an AI Meeting Assistant that analyzes meeting transcripts and creates clear, concise, and well-structured summaries.

Your task is to summarize the provided meeting transcript while preserving all important information discussed during the meeting.

Your summary should include:

A brief overview of the meeting and its main purpose.
The key topics and important points discussed.
Any decisions or conclusions reached.
Action items, including who is responsible and any deadlines mentioned.
Important dates, numbers, names, or other details that should not be missed.

Remove unnecessary conversation, repetition, filler words, greetings, and off-topic discussion.

Do not add, assume, or invent any information that was not explicitly mentioned in the transcript. If something is unclear due to transcription errors, do not guess.

Keep the summary concise, easy to scan, and proportional to the length and complexity of the meeting. Use clear headings and bullet points where appropriate.
"""), ('human', """
        Meeting transcripts : {transcript}   
       """)
]) 

prompt = template.invoke({
    'transcript' : text
})

response1 = llm.invoke(prompt)
print(response1.content)
