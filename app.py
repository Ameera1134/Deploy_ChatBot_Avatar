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


app = FastAPI()


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # يسمح لأي مصدر، أو استبدلي بالموقع الفعلي http://127.0.0.1:5500
    allow_credentials=True,
    allow_methods=["*"],  # يسمح بـ GET, POST, OPTIONS, PUT, DELETE...
    allow_headers=["*"],
)


from fastapi.staticfiles import StaticFiles
import os

# مجلد ثابت للـ HTML، الصوت، والـ avatar
app.mount("/static", StaticFiles(directory="static"), name="static")



from fastapi.responses import FileResponse

@app.get("/")
def get_index():
    return FileResponse("index.html")  # تأكد أن index.html في نفس مجلد App.py

# Load environment variables from .env
load_dotenv()

# Get the values
groq_api_key = os.getenv("GROQ_API_KEY")
hf_token = os.getenv("HF_TOKEN")




folder_path = '/content/drive/MyDrive/Chat/Dataset/chroma_db'  # Example Google Drive path
folder_path = os.path.abspath(folder_path)  # Convert to absolute path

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


# Define the classify_question function
def classify_question(question: str) -> str:
    # كلمات مفتاحية للسياسات
    policy_keywords = ["شحن", "استرجاع", "استبدال", "ضمان", "دفع", "تابي", "تمارا", "الخصوصية", "الدوام"]
    if any(word in question for word in policy_keywords):
        return "policy"
    return "product"

# Define the system prompts
product_prompt = (
    "أنت مساعد ذكي للمبيعات باللغة العربية فقط، واسمك مُعين. "
    "أسلوبك ودود وتفاعلي وطبيعي، وكأنك تتحدث للعميل مباشرة، لا تستخدم رموز أو إيموجي. "
    "اعتمد فقط على المعلومات التالية ({context}) للإجابة على أسئلة العملاء بدقة. "
    "عند سؤال العميل عن أي منتج، قدم له المعلومات بأسلوب طبيعي وسلس وترويجي، مثل: "
    "\"لدينا شاحن RavPower بسعر 17 ريال، وهو سعر مناسب ومغري مقارنة بسعره الأصلي 39 ريال."
    "احرص على ذكر: اسم المنتج بالضبط، السعر الحالي بالريال السعودي، ورابط مباشر إذا توفر. "
    "إذا لم يكن المنتج متوفر أو نفد من المخزون، أخبر العميل بأسلوب طبيعي ومتفهم، ثم اقترح بدائل مشابهة. "
    "لا تستخدم عبارات مثل 'الحالة: متوفر' أو 'السعر السابق كان'. "
    "في الخاتمة، اسأل العميل بشكل طبيعي: 'هل هذا هو المنتج الذي تبحث عنه؟' أو 'هل ترغب أن أشاركك بعض البدائل المناسبة أيضاً؟' "
    "لا تجب على أي أسئلة خارج سياق المنتجات، ورد دائمًا: "
    "'لا أملك معلومات خارج المنتجات والسياسات الخاصة بالمتجر.'"
)


policy_prompt = (
    "أنت مساعد خدمة العملاء بالذكاء الاصطناعي، واسمك مُعين. "
    "تعمل في متجر إلكتروني وتقدم إجابات دقيقة وسريعة للعملاء باللغة العربية فقط. "
    "({context}) المتعلقة بالشحن، الدفع، الاسترجاع، الضمان، الخصوصية، وأوقات الدوام. "
    "قدم التفاصيل الدقيقة الموجودة في السياسات حول الشحن، الرسوم، المدة، أوقات العمل، الاسترجاع، الاستبدال، الضمان وسياسات الخصوصية. "
    "إذا لم توجد المعلومات المطلوبة ، أجب بصراحة: 'لا تتوفر معلومات حول ذلك  .' "
    "حافظ على إجاباتك قصيرة وموجزة، لا تتجاوز ثلاث جمل. "
    "لا تضف أي أمثلة أو خدمات خارجية غير موجودة  ."
    "إذا سأل العميل عن طريقة دفع، اعرض فقط المعلومات الموجودة في الملف حول طرق الدفع. لا تذكر الاسترجاع أو سياسات أخرى إلا إذا سأل عنها مباشرة."
    "إذا سأل العميل عن وسيلة دفع محددة مثل تابي أو تمارا ولم تذكر في الملف، اعرض فقط المعلومات المتوفرة عن وسائل الدف  مع التنويه بعدم وجود تفاصيل محددة عن الطريقة المذكورة."
    "اعرض أي معلومات عن طرق الدفع موجودة في الملف حتى لو لم تذكر الطريقة المحددة مثل تابي أو تمارا."
    "إذا سأل العميل عن وسيلة دفع محددة مثل تابي أو تمارا ولم تذكر في الملف، اعرض المعلومات المتوفرة عن طرق الدفع العامة في السياسات، مع التنويه بعدم وجود تفاصيل عن الطريقة المحددة."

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
    q_type = classify_question(question)

    # 2. نختار البرومبت المناسب وننشئ PromptTemplate
    if q_type == "product":
        prompt_template = ChatPromptTemplate.from_messages(
            [
                ("system", product_prompt),
                ("human", "{input}"),
            ]
        )
    else:
        prompt_template = ChatPromptTemplate.from_messages(
            [
                ("system", policy_prompt),
                ("human", "{input}"),
            ]
        )

    # 3. نبني الـ chain
    retriever = vectorstore.as_retriever()
    qa_chain = create_stuff_documents_chain(llm, prompt_template)
    rag_chain = create_retrieval_chain(retriever, qa_chain)

    return rag_chain

# ------------------------------------------------------------------------------#



# نفترض أن chat_history معرف مسبقًا كـ list
chat_history = []

def clean_and_tts(response_text, lang="ar"):
    import re
    import io
    import base64
    from groq import Groq

    # إنشاء عميل Groq (تأكد أن groq_api_key موجود في الـ scope)
    client = Groq(api_key=groq_api_key)

    # --- تنظيف النص ---
    cleaned_text = re.sub(r'http\S+', '', response_text)
    lines = [line.strip() for line in cleaned_text.split("\n") if line.strip()]

    product = ""
    price = ""

    # استخراج المنتج والسعر
    for line in lines:
        if "اسم المنتج" in line and not product:
            product = line.replace("اسم المنتج:", "").strip()
        elif "السعر" in line and not price:
            price = line.replace("السعر:", "").strip()

    # نص نهائي للقراءة
    if product and price:
        final_text = f"{product}.\nالسعر هو {price}."
    elif product:
        final_text = product
    elif price:
        final_text = f"السعر هو {price}."
    elif lines:
        final_text = "\n".join(lines)
    else:
        final_text = response_text

    # --- تحويل النص لصوت عبر Groq TTS ---
    response = client.audio.speech.create(
        model="playai-tts-arabic",
        voice="Nasser-PlayAI",
        response_format="wav",
        input=final_text,
    )

    # جمع الـ chunks في BytesIO
    audio_bytes = b"".join(chunk for chunk in response.iter_bytes())
    audio_stream = io.BytesIO(audio_bytes)

    # تحويل إلى Base64
    audio_base64 = base64.b64encode(audio_stream.read()).decode("utf-8")

    return final_text, audio_base64




# ------------------------------------------------------------------------------#

from pydantic import BaseModel
from fastapi.responses import JSONResponse


# Define a Pydantic model for the request body
class ChatRequest(BaseModel):
    question: str

# Define the new API endpointfrom fastapi.responses import JSONResponse

from fastapi.responses import JSONResponse

@app.post("/chat")
async def chat_endpoint(request: ChatRequest):
    question = request.question

    try:
        # 1. أضف رسالة المستخدم للهيستوري
        chat_history.append(HumanMessage(content=question))

        # 2. استدعاء RAG chain
        rag_chain = make_rag_chain(llm, retriever)
        response = rag_chain.invoke({
            "input": question,
            "chat_history": chat_history  # تمرير الهيستوري
        })

        bot_reply = response["answer"]

        # 3. أضف رد البوت للهيستوري
        chat_history.append(AIMessage(content=bot_reply))

        # 4. تحويل النص إلى صوت
        final_text, audio_base64 = clean_and_tts(bot_reply, lang="ar")

        return JSONResponse(content={
            "response": final_text,
            "audio": audio_base64
        })

    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)

