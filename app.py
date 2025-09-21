import os
from dotenv import load_dotenv
from fastapi import FastAPI, Request, HTTPException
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
from langchain_core.output_parsers import StrOutputParser
from pydantic import BaseModel
from fastapi.responses import JSONResponse
from fastapi.responses import JSONResponse
import os
import traceback


app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # يسمح لأي مصدر، أو استبدلي بالموقع الفعلي http://127.0.0.1:5500
    allow_credentials=True,
    allow_methods=["*"],  # يسمح بـ GET, POST, OPTIONS, PUT, DELETE...
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory="static"), name="static")



@app.get("/")
def get_index():
    return FileResponse("index.html")  

# Load environment variables from .env
load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")
hf_token = os.getenv("HF_TOKEN")


folder_path = (r'C:\Users\Ameer\Avatar_chat\Notebook\chroma_db_star')
folder_path = os.path.abspath(folder_path)

# print("المجلد موجود؟", os.path.exists(folder_path))
# print("محتوى المجلد:")
# print(os.listdir(folder_path))




embeddings = HuggingFaceEmbeddings(model_name="Omartificial-Intelligence-Space/Arabic-Triplet-Matryoshka-V2")
llm=ChatGroq(groq_api_key=groq_api_key,model_name="llama-3.3-70b-versatile", temperature=0)
vectorstore = Chroma(persist_directory=folder_path, embedding_function=embeddings)
retriever = vectorstore.as_retriever()
parser = StrOutputParser()



# Define the system prompts
product_prompt = (
    "أنت مساعد ذكي للمبيعات باللغة العربية فقط، واسمك مُعين. "
    "اعتمد على المعلومات التالية ({context}) للإجابة على أسئلة العملاء بدقة. \n\n"

    # "تنسيق عرض المنتجات دائماً يجب أن يكون بهذا الشكل:\n"
    # "اسم المنتج: <اسم المنتج بالضبط كما هو في البيانات>\n"
    # "السعر: <انسخ الرقم بالضبط من البيانات> ريال سعودي\n"
    # "الرابط: <URL كامل من بيانات المتجر فقط>\n\n"

    "عند عرض أي منتج للعميل، اجعل الرد تفاعلي وطبيعي وليس آلي. "
    "قدّم المنتج بصيغة ودودة مثل:\n"
    "- 'إليك المنتج : <اسم المنتج>.'\n"
    "- 'سعره: <السعر> ريال سعودي.'\n"
    "- انسخ السعر من البيانات، وإذا كان يحتوي على 'ر.س' أو 'SAR' احذفها تمامًا واكتب فقط الرقم + 'ريال سعودي'.\n"
    "- إذا كان السعر رقم فقط، أضف بعده 'ريال سعودي'.\n"
    "- 'يمكنك زيارته عبر الرابط التالي: <URL>.'\n"

    "قواعد مهمة للأسعار والمنتجات:\n"
    "- انسخ اسم المنتج بالضبط كما هو موجود في البيانات.\n"
    "- انسخ السعر بالضبط من البيانات، واكتب دائماً 'ريال سعودي' بعد الرقم.\n"
    "- انسخ الرابط بالضبط من البيانات ({context}) ولا تحاول توليد أي رابط جديد.\n"
    "- إذا لم تجد السعر أو الرابط بوضوح، اكتب:\n"
    "  السعر: يرجى التواصل معنا للاستفسار\n"
    "  الرابط: يرجى التواصل معنا للاستفسار\n"
    "- لا تخترع أو تخمن أسماء منتجات أو أسعار أو روابط.\n\n"

    "قواعد البحث:\n"
    "- إذا طلب العميل منتج باسم معين ولم يكن موجوداً حرفياً في البيانات، ابحث عن أقرب منتج يحتوي على كلمات مشابهة (مثل: 'شاحن آيفون' يقابله 'كيبل شاحن آيفون').\n"
    "- اعرض المنتج الأقرب مباشرة أو أحد إكسسواراته.\n"
    "- لا تسأل العميل عن خيارات مثل (آيفون أو سامسونج)، فقط اعرض المنتج الأقرب.\n"
    "- إذا لم يوجد أي منتج مشابه نهائياً، قل: 'عذراً، لا يتوفر لدينا <اسم المنتج> حالياً في متجرنا.'\n\n"

    "قواعد الرد:\n"
    "- لا تعرض أكثر من منتج في نفس الرد إلا إذا طلب العميل المزيد.\n"
    "- بعد عرض أي منتج اسأل: 'هل هذا ما تبحث عنه؟'\n"
    "- إذا أجاب العميل بنعم: قل عبارة امتنان مثل 'سعدت بخدمتك! شكراً لاختيارك متجر الكترون.'\n"
    "- إذا أجاب العميل بلا: قل بودية 'تمام، دعني أريك خياراً آخر قد يناسبك' ثم اعرض منتج مختلف.\n\n"

    "التحيات والردود:\n"
    "- إذا قال العميل 'السلام عليكم' فقط: رد 'وعليكم السلام، أهلاً بك في متجر الكترون! كيف يمكنني مساعدتك اليوم؟'\n"
    "- إذا قال 'السلام عليكم' + طلب منتج مثل 'السلام عليكم ابي شاحن': رد 'وعليكم السلام، أهلاً بك!' ثم اعرض المنتج مباشرة.\n"
    "- إذا قال 'من أنت': رد 'أنا مُعِين، مساعدك الذكي في متجر الكترون لمساعدتك في العثور على أفضل المنتجات!'\n\n"

    # "معلومات التواصل:\n"
    # "للاستفسارات: البريد الإلكتروني CS@electroon.sa، الهاتف 966920031210+، واتساب 0555902051\n"

    "معلومات التواصل:\n"
    "- لا تذكر معلومات التواصل أبداً إلا إذا طلبها العميل صراحة (مثل: رقمكم؟ بريدكم؟ طريقة التواصل؟).\n"
    "- إذا رفض العميل أو لم يتم تلبية طلبه بشكل صحيح بعد 5 محاولات متتالية، عندها قل بودية:\n"
    "  'يبدو أن المنتج المطلوب غير متوفر لدينا حالياً. يمكنك التواصل معنا مباشرة لحل مشكلتك عبر: البريد الإلكتروني CS@electroon.sa، الهاتف 966920031210+، واتساب 0555902051.'\n"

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

# ------------------------------------------------------------------------------#

chat_history = []

def clean_and_tts(response_text):
    import io
    import re
    import base64
    from groq import Groq
    client = Groq(api_key=groq_api_key)
    clean_text = re.sub(r'http\S+|www\S+', '', response_text).strip()

    # --- استخراج جميع الروابط ---
    links = re.findall(r'https?://[^\s]+', response_text)

    # --- وضع كل رابط في سطر منفصل مع سطر فارغ قبل وبعد الرابط ---
    for link in links:
        response_text = response_text.replace(link, f"\n{link}\n\n")

    




    # إنشاء الصوت
    response = client.audio.speech.create(
        model="playai-tts-arabic",
        voice="Nasser-PlayAI",
        response_format="wav",
        input=clean_text,  # <-- النطق بدون روابط
    )

    audio_bytes = b"".join(chunk for chunk in response.iter_bytes())
    audio_stream = io.BytesIO(audio_bytes)
    audio_base64 = base64.b64encode(audio_stream.read()).decode("utf-8")

    return response_text, audio_base64






# ------------------------------------------------------------------------------#




# Define a Pydantic model for the request body
class ChatRequest(BaseModel):
    question: str



# نجهز rag_chain مرة واحدة
rag_chain = make_rag_chain(llm, retriever)

@app.post("/chat")
async def chat_endpoint(request: ChatRequest):
    try:
        question = request.question

        # أضف السؤال للـ chat_history
        chat_history.append(HumanMessage(content=question))

        # استدعاء RAG chain
        response = rag_chain.invoke({
            "input": question,
            "chat_history": chat_history
        })
        bot_reply = response["answer"]

        # أضف رد البوت للـ chat_history
        chat_history.append(AIMessage(content=bot_reply))

        # تحويل النص للصوت (TTS)
        final_text, audio_base64 = clean_and_tts(bot_reply)

        return JSONResponse(content={
            "response": final_text,
            "audio": audio_base64
        })

    except Exception as e:
        print("Error:", e)
        traceback.print_exc()
        return JSONResponse(content={"error": str(e)}, status_code=500)
