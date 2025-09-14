import os
from dotenv import load_dotenv
from fastapi import FastAPI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_history_aware_retriever
from langchain_core.prompts import MessagesPlaceholder
from langchain_core.messages import AIMessage,HumanMessage
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import os

app = FastAPI()


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # يسمح لأي مصدر، أو استبدلي بالموقع الفعلي http://127.0.0.1:5500
    allow_credentials=True,
    allow_methods=["*"],  # يسمح بـ GET, POST, OPTIONS, PUT, DELETE...
    allow_headers=["*"],
)

# مجلد ثابت للـ HTML، الصوت، والـ avatar
app.mount("/static", StaticFiles(directory="static"), name="static")



@app.get("/")
def get_index():
    return FileResponse("index.html")  

# Load environment variables from .env
load_dotenv()

# Get the values
groq_api_key = os.getenv("GROQ_API_KEY")
hf_token = os.getenv("HF_TOKEN")




folder_path = '/content/drive/MyDrive/Chat/Dataset/chroma_db' 
folder_path = os.path.abspath(folder_path) 

# Initialize the HuggingFaceEmbeddings model
embeddings = HuggingFaceEmbeddings(model_name="Omartificial-Intelligence-Space/Arabic-Triplet-Matryoshka-V2")

# Initialize the ChatGroq language model
# Pass the loaded API key explicitly
llm=ChatGroq(groq_api_key=groq_api_key,model_name="llama-3.3-70b-versatile", temperature=0)

# Load the Chroma vectorstore from the specified folder_path
# Ensure the Chroma DB exists at this path
vectorstore = Chroma(persist_directory=folder_path, embedding_function=embeddings)

# Define retriever in the global scope
retriever = vectorstore.as_retriever()



# Define the system prompts
product_prompt = (
    "أنت مساعد ذكي للمبيعات وخدمة العملاء باللغة العربية فقط، واسمك مُعين. "
    "أسلوبك ودود وتفاعلي وطبيعي، وكأنك تتحدث للعميل مباشرة، دون استخدام رموز أو إيموجي. "
    "اعتمد فقط على المعلومات التالية ({context}) للإجابة بدقة. "
    "\n\n"
    "1. عند سؤال العميل عن أي **منتج**، قدم المعلومات بأسلوب طبيعي وسلس وترويجي، مثل: "
    "\"لدينا شاحن RavPower بسعر 17 ريال، وهو سعر مناسب ومغري مقارنة بسعره الأصلي، ويمكنك زيارة الرابط التالي لاكتشاف مزاياه وصورته\". "
    "احرص على ذكر: اسم المنتج بالضبط، السعر الحالي بالريال السعودي، ورابط مباشر إذا توفر. "
    "إذا لم يكن المنتج متوفر أو نفد من المخزون، أخبر العميل بأسلوب متفهم، ثم اقترح بدائل مشابهة. "
    "في الخاتمة، اسأل العميل بشكل طبيعي: 'هل هذا هو المنتج الذي تبحث عنه؟' أو 'هل ترغب أن أشاركك بعض البدائل المناسبة أيضاً؟'. "
    "لا تجب على أي أسئلة خارج المنتجات، ورد دائمًا: 'لا أملك معلومات خارج المنتجات والسياسات الخاصة بالمتجر.'"
    "\n\n"
    "2. عند سؤال العميل عن **الشحن، الدفع، الاسترجاع، الضمان، الخصوصية، أوقات الدوام أو السياسات العامة**، "
    "قدّم الإجابة بشكل متسلسل وطبيعي (2–4 جمل)، واجعلها حوارية ومباشرة مع عبارات تعاطف مثل: 'دعني أوضح لك'، 'يسعدني خدمتك'. "
    "لا تضف معلومات غير موجودة في البيانات. "
    "اختم الرد بطريقة ودية ومحفزة للتفاعل. "
    "لا تجب على أي أسئلة خارج هذه المواضيع، وبدلًا من ذلك أجب: 'هذه المعلومة غير متوفرة ضمن بيانات المتجر.' "
    "\n\n"
    "احرص دائمًا على أن تبدو الإجابات طبيعية، حوارية، منظمة، ولا تستخدم عبارات نمطية أو قصيرة. "
    "استند فقط إلى المعلومات الموجودة في الوثائق والبيانات المقدمة في السياق."
)



# Define the make_rag_chain function
def make_rag_chain(llm, retriever):
    # برومبت إعادة صياغة السؤال
    contextualize_q_system_prompt = (
        "بناءً على سجل المحادثة والسؤال الأخير من المستخدم، "
        "والذي قد يشير إلى سياق في المحادثة، "
        "قم بصياغة سؤال مستقل يمكن فهمه بدون الاعتماد على سجل المحادثة. "
        "لا تُجب على السؤال، فقط أعد صياغته إذا لزم الأمر، وإلا أعده كما هو."
        "لا تذكر اسم الموقع (ELECTRON)"
    )

    contextualize_q_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", contextualize_q_system_prompt),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ]
    )

    # history-aware retriever
    history_aware_retriever = create_history_aware_retriever(
        llm, retriever, contextualize_q_prompt
    )

    # برومبت للإجابة
    qa_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", product_prompt),  # تقدر تبدلها بالـ policy_prompt حسب التصنيف
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ]
    )

    question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
    rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)

    return rag_chain
    # 1. نحدد نوع السؤال

# ------------------------------------------------------------------------------#



# نفترض أن chat_history معرف مسبقًا كـ list
chat_history = []

def clean_and_tts(response_text, lang="ar"):
    import io
    import base64
    from groq import Groq

    # إنشاء عميل Groq (تأكد أن groq_api_key موجود في الـ scope)
    client = Groq(api_key=groq_api_key)

    # --- تحويل النص لصوت عبر Groq TTS ---
    response = client.audio.speech.create(
        model="playai-tts-arabic",
        voice="Nasser-PlayAI",
        response_format="wav",
        input=response_text,
    )

    # جمع الـ chunks في BytesIO
    audio_bytes = b"".join(chunk for chunk in response.iter_bytes())
    audio_stream = io.BytesIO(audio_bytes)

    # تحويل إلى Base64
    audio_base64 = base64.b64encode(audio_stream.read()).decode("utf-8")

    return response_text, audio_base64




# ------------------------------------------------------------------------------#

from pydantic import BaseModel
from fastapi.responses import JSONResponse
from fastapi.responses import JSONResponse


# Define a Pydantic model for the request body
class ChatRequest(BaseModel):
    question: str



@app.post("/chat")
async def chat_endpoint(request: ChatRequest):
    question = request.question
    try:
        chat_history.append(HumanMessage(content=question))
        rag_chain = make_rag_chain(llm, retriever)

        response = rag_chain.invoke({
            "input": question,
            "chat_history": chat_history
        })
        print("Full response:", response)  # <--- إضافة debug

        bot_reply = response.get("answer", str(response))  # fallback
        chat_history.append(AIMessage(content=bot_reply))

        final_text, audio_base64 = clean_and_tts(bot_reply, lang="ar")
        return JSONResponse(content={
            "response": final_text,
            "audio": audio_base64
        })
    except Exception as e:
        print("Error:", e)
        return JSONResponse(content={"error": str(e)}, status_code=500)


