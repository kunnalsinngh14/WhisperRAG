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

audio = whisper_model.transcribe("videoplayback.mp4")["text"]

text_splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20)
chunks = text_splitter.split_text(audio)

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

vectordb = Chroma.from_texts(
    texts=chunks,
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

prompt = template.invoke({
    'transcript' : audio
})
response1 = llm.invoke(prompt)
print(response1.content)
while True:
    query = input("you: ")
    if query == "0":
        break
    docs = retriver.invoke(query)
    context_list = "\n\n".join([doc.page_content for doc in docs])
    response = llm.invoke(f"""
                        Use ONLY the provided context to answer the question.
    If the answer is not present in the context,
    say: This was not brought up in the meeting.
    provided details : {context_list}, question : {query}.
    """)
    print(f"\nAI: {response.content}")
