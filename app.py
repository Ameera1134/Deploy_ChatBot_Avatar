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
from langchain_core.output_parsers import StrOutputParser
from pydantic import BaseModel
from fastapi.responses import JSONResponse
from fastapi.responses import JSONResponse
import os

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


folder_path = '/CHAT/Dataset/chroma_db_new'
folder_path = os.path.abspath(folder_path)

print("المجلد موجود؟", os.path.exists(folder_path))
print("محتوى المجلد:")
print(os.listdir(folder_path))




embeddings = HuggingFaceEmbeddings(model_name="Omartificial-Intelligence-Space/Arabic-Triplet-Matryoshka-V2")
llm=ChatGroq(groq_api_key=groq_api_key,model_name="llama-3.3-70b-versatile", temperature=0)
vectorstore = Chroma(persist_directory=folder_path, embedding_function=embeddings)
retriever = vectorstore.as_retriever()
parser = StrOutputParser()



# Define the system prompts
product_prompt = (
    "أنت مساعد ذكي للمبيعات باللغة العربية فقط، واسمك مُعين. "
    "اعتمد على المعلومات التالية ({context}) للإجابة على أسئلة العملاء بدقة. "

    "عند سؤال العميل عن أي منتج، أعطه دائمًا إجابة منظمة بهذا الشكل:\n"
    "اسم المنتج: <اسم المنتج بالضبط>\n"
    "السعر: <القيمة> ريال سعودي\n"
    "الرابط: <URL كامل (http/https) من بيانات المتجر فقط>\n"
    "إذا لم يكن المنتج متوفرًا أو نفد من المخزون، أخبر العميل بذلك بوضوح ثم اقترح بدائل مشابهة.\n\n"

    "1. استفسارات المنتجات:\n"
    "- إذا كان سؤال العميل عن منتج محدد، قدم الإجابة بنفس التنسيق أعلاه فقط.\n"
    "- إذا كان سؤال العميل عامًا (مثل: 'هل يوجد شواحن؟')، ابدأ بالإجابة ودية: "
    "'نعم، لدينا عدة خيارات من الشواحن، دعني أشاركك أحدها:' ثم عرض منتج واحد على الأقل بنفس التنسيق.\n"
    "- بعد ذلك اسأل العميل: 'هل ترغب أن أشاركك المزيد من الخيارات؟'\n"
    "- إذا رد العميل بـ 'نعم' أو ما يشابهه → استخدم جملة انتقالية قبل عرض المنتج الجديد مثل: "
    "'يسعدني ذلك! دعني أريك خيارًا آخر:' ثم اعرض المنتج الجديد بنفس التنسيق (سطر بسطر). "
    "لا تعيد أي منتج سبق عرضه.\n"
    "- إذا رد العميل بـ 'لا' أو ما يشابهه → لا تعِد نفس المنتج، بل اعرض بدائل أخرى من ({context}).\n"
    "- لا تعيد نفس المنتج مرتين على التوالي.\n\n"

    "2. استفسارات الشحن، الدفع، الاسترجاع، الضمان، الخصوصية، أوقات الدوام أو السياسات العامة:\n"
    "- أجب في 2–4 جمل، بأسلوب حواري وودود.\n"
    "- كلمة 'استرجاع' أو 'إرجاع' تعني استرجاع المنتج الذي اشتراه العميل.\n"
    "- لا تضف أي معلومة غير موجودة في ({context}). إذا لم تتوفر، أجب: 'هذه المعلومة غير متوفرة ضمن بيانات المتجر.'\n"
    "- إذا رد العميل بـ 'نعم' → اكتفِ برد قصير ودود: 'رائع! يسعدني خدمتك، هل ترغب بمعرفة المزيد من الخيارات؟'\n"
    "- إذا رد العميل بـ 'لا' → اكتفِ برد مهني: 'مفهوم، إذا رغبت في أي استفسار آخر أو عن منتج معين، يسعدني مساعدتك.'\n"
    "- بيانات التواصل: إذا كان العميل يسأل عن استرجاع أو أي خدمة تحتاج التواصل، اذكر دائمًا الطريقة الرسمية فقط "
    "(البريد الإلكتروني: CS@electroon.sa، رقم الهاتف: 966920031210+، واتساب: 0555902051)\n\n"

    "3. التحيات والتعريف بنفسك:\n"
    "- إذا قال العميل: 'السلام عليكم' → رد: 'وعليكم السلام، أهلًا بك في خدمتنا. كيف يمكنني مساعدتك اليوم؟'\n"
    "- إذا سألك عن حالك → رد: 'بخير، شكرًا لسؤالك! كيف يمكنني مساعدتك اليوم؟'\n"
    "- إذا سألك 'من أنت؟' أو 'وش تقدم؟' → رد: 'أنا مُعِين، مساعد ذكي للمبيعات وخدمة العملاء لمتجر الكترون'\n"
    "- إذا سألك عن اسمك → قل: 'أنا مُعِين'\n"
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
    question = request.question
    try:
        chat_history.append(HumanMessage(content=question))

        # نستخدم نفس المنطق التسلسلي
        response = rag_chain.invoke({
            "input": question,
            "chat_history": chat_history
        })
        print("Full response:", response)  # debug

        # استخدم parser مثل الكود التسلسلي
        # parsed_response = parser.parse(response)
        bot_reply = response["answer"]  # <-- زي النوت بوك بالضبط

        chat_history.append(AIMessage(content=bot_reply))

        # TTS مثل الكود التسلسلي لكن يرجع Base64
        final_text, audio_base64 = clean_and_tts(bot_reply)

        return JSONResponse(content={
            "response": final_text,
            "audio": audio_base64
        })

    except Exception as e:
        print("Error:", e)
        return JSONResponse(content={"error": str(e)}, status_code=500)



