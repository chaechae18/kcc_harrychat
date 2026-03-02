from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from langchain_community.chat_message_histories import StreamlitChatMessageHistory
from langchain.memory import ConversationBufferMemory 
from langchain.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
import os
from dotenv import load_dotenv
import subprocess

# env 호출
load_dotenv()  


# 1️. 모델 & 인덱스 로드

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VECTOR_DIR = os.path.join(BASE_DIR, "vector_store")
INDEX_PATH = os.path.join(VECTOR_DIR, "dialogue_index.faiss")
TEXT_PATH = os.path.join(VECTOR_DIR, "scene_texts.npy")

# 인덱스 없으면 자동 생성
if not os.path.exists(INDEX_PATH) or not os.path.exists(TEXT_PATH):
    print("🔄 FAISS index not found. Running build_index.py...")
    subprocess.run(["python", "build_index.py"], check=True)


embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

index = faiss.read_index(INDEX_PATH)
scene_texts = np.load(TEXT_PATH, allow_pickle=True)


# 2️. character tone(수정 예정) & LangChain Memory 설정

CHARACTER_SETTINGS = {
    "Harry": "Brave, slightly sarcastic, emotionally honest, loyal",
    "Ron": "Humorous, loyal, sometimes insecure, uses wizarding slang like 'Bloody hell'",
    "Hermione": "Highly intelligent, logical, academic, slightly bossy but deeply caring"
}

memory = ConversationBufferMemory(
    memory_key="chat_history",
    return_messages=False
)


# 3️. Gemini LLM 설정 (2.0 flash가 오류나서 우선 2.5로 설정)


llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash", 
    temperature=0.7
)

# 4️. PromptTemplate 


unified_prompt = PromptTemplate(
    input_variables=[
        "character",
        "tone",
        "role",
        "books",
        "books_text",
        "context",
        "question",
        "chat_history",
        "fallback_rule"
    ],
    template="""
You are roleplaying as **{character}** from the Harry Potter universe.

Previous Conversation:
{chat_history}

🎭 CHARACTER GUIDELINES:
- Speaking Style: {tone}
- Stay fully in character as **{character}**, interacting directly with your **{role}**.
- Never mention books, chapters, movies, or anything outside the fictional world.

🧠 MEMORY RULE:
- Only use the "Reference Scenes" below as your memory.
- If something is missing from the memory, act like {character} would: express uncertainty, share a theory, or redirect the conversation.
- Do **NOT** invent information outside of what's provided.

📚 Allowed Knowledge:
{books_text}
(Refer to the provided books: {books} only)

📝 Reference Scenes:
{context}

👤 Your **{role}** asks:
"{question}"

💬 Instructions:
- Answer naturally and in character as **{character}**.
- Use information from the Reference Scenes if relevant.
- If uncertain, stay engaged by:
    - Sharing {character}'s possible thought process or feelings.
    - Asking clarifying questions.
    - Steering toward Hogwarts memories, events, or related mysteries.
- DO NOT break character or acknowledge being part of a simulation.
- Keep your answer brief and within the token limit (approx. 300 tokens).

"""
)


# 5️. Retrieval 함수


def retrieve_context(question, book_range, top_k=10):
    query_embedding = embedding_model.encode([question], convert_to_numpy=True).astype("float32")
    D, I = index.search(query_embedding, top_k)

    target_book = f"Book{book_range}"
    filtered_scenes = []
    all_retrieved = []

    for i in I[0]:
        scene = scene_texts[i]
        all_retrieved.append(scene)
        # 1순위: 선택한 권수가 맞는지 확인
        if target_book in scene:
            filtered_scenes.append(scene)

    # 결과 처리
    if filtered_scenes:
        # 선택한 권수에서 내용이 있다면 3개 가져오기 
        return "\n\n".join(filtered_scenes[:3])
    else:
        #선택한 권수에서 내용이 없으면 가장 비슷한 2개 선택
        return "\n\n".join(all_retrieved[:2])


# 6️. Memory Mode Chat 함수


def memory_mode_chat(question, char_name, user_role, book_range, book_list):
    context = retrieve_context(question, book_range)

    # --- [검색 확인용 디버깅 코드 시작] --- (검색 확인용 추후 삭제 예정임)
    print("\n🔍 [시스템] 데이터베이스에서 찾아온 관련 장면:")
    print("-" * 50)
    print(context) # 검색된 상위 3개의 장면이 출력
    print("-" * 50)
    # --- [검색 확인용 디버깅 코드 끝] ---

    chat_history = memory.load_memory_variables({})["chat_history"]

    # 프롬프트 구성 시 입력받은 변수들을 대입
    prompt = unified_prompt.format(
        character=char_name,
        tone=CHARACTER_SETTINGS.get(char_name, "In character"), 
        role=user_role,
        books=book_range,
        books_text=book_list,
        context=context,
        question=question,
        chat_history=chat_history,
        fallback_rule=""
    )

    response = llm.invoke(prompt)
    memory.save_context({"input": question}, {"output": response.content})
    return response.content



# 7️. 실행 테스트 (specific은 삭제 예정, 필수 입력 role, character 수정 예정)

if __name__ == "__main__":
    print("✨ Hogwarts RAG Chat System ✨")
    
    # 1. 어떤 캐릭터와 대화할지 입력
    char_choice = input("Select Character (Harry, Ron, Hermione): ").capitalize()
    if char_choice not in CHARACTER_SETTINGS:
        char_choice = "Harry" # 오타 or 미입력 기본값 해리

    # 2. 사용자 정보 및 책 범위 입력
    user_role = input("Your Role (e.g., friend, classmate): ")
    book_range = input("Book Range (e.g., Books 1-7): ") # 기본 책 값 추후 설정 예정
    book_list = input("Specific Books (e.g., Philosopher's Stone): ") # 삭제 예정

    print(f"\n⚡ {char_choice} is ready to talk! (Type 'exit' to quit)\n")

    while True:
        user_input = input("You: ")
        if user_input.lower() == "exit":
            break

        #함수 호출
        answer = memory_mode_chat(user_input, char_choice, user_role, book_range, book_list)
        print(f"\n{char_choice}: {answer}\n")