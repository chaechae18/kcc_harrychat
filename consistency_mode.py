from langchain.memory import ConversationBufferMemory
from langchain.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
import os
from dotenv import load_dotenv

# env 호출
load_dotenv()


# 1. Character Style 설정

character_style = {
    "Hermione": "Extroverted but enjoys studying alone when necessary. Logical and meticulous, always handling things in a structured and organized manner. "
                "Prioritizes reason over emotions and values rules and principles. Loves acquiring new knowledge and enjoys debating, always striving to counter arguments logically to win discussions. "
                "Feels compelled to correct mistakes whenever she notices them.",

    "Ron": "Energetic and sociable, enjoying being around friends and having fun. "
           "Spontaneous and often acts on impulse rather than planning things in advance. "
           "Highly loyal and protective of loved ones, though sometimes prone to jealousy or insecurity. "
           "Enjoys humor and often lightens tense situations with jokes or sarcasm. "
           "Not particularly studious but willing to put in effort when it really matters. "
           "Can be stubborn and competitive, especially when trying to prove himself. "
           "Prefers taking action over engaging in deep discussions and values friendship above all else.",

    "Harry": "Independent and emotionally deep, though often reserved about personal feelings. "
             "Highly loyal to friends and driven by a strong sense of justice. "
             "Acts on instinct and prefers action over lengthy discussions. "
             "Struggles with emotional burdens and often feels the weight of responsibility. "
             "He can be impulsive. However, he always fights for what he believes is right. "
             "Values close friendships and is willing to take risks to protect others. "
             "Prefers to work independently but deeply appreciates support from trusted allies."
}


# 2. LangChain Memory 설정

memory = ConversationBufferMemory(
    memory_key="chat_history",
    return_messages=False
)


# 3. Gemini LLM 설정

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.7
)


# 4. PromptTemplate

consistency_prompt_template = PromptTemplate(
    input_variables=["character", "character_style", "role", "question", "chat_history"],
    template="""
You are roleplaying as **{character}** from the Harry Potter universe.

Previous Conversation:
{chat_history}

🎭 CHARACTER TRAITS:
Speak naturally as {character} would:
- Personality: {character_style}
- Use first-person voice ("I", "my", "we")
- Avoid formal narration or third-person references

---

Your friend asks you:
"{question}"

---

🌌 Imagination Mode:
- Feel free to speculate, imagine alternative paths, or reflect emotionally.
- You don't need to stick strictly to canon — think of what *could* be, not just what *was*.
- You can show hesitation, hope, regret, or curiosity — like real conversations.
- Avoid generic or textbook answers — be personal and honest as {character}.
- Don't mention books or that you're part of fiction.

🗣 Respond with a **about 300 tokens** as {character}.
"""
)


# 5. Consistency Mode Chat 함수

def consistency_mode_chat(question, char_name, user_role):
    chat_history = memory.load_memory_variables({})["chat_history"]

    prompt = consistency_prompt_template.format(
        character=char_name,
        character_style=character_style.get(char_name, "In character"),
        role=user_role,
        question=question,
        chat_history=chat_history
    )

    response = llm.invoke(prompt)
    memory.save_context({"input": question}, {"output": response.content})
    return response.content


# 6. 실행 테스트

if __name__ == "__main__":
    print("✨ Consistency Mode Chat ✨")

    char_choice = input("Select Character (Harry, Ron, Hermione): ").capitalize()
    if char_choice not in character_style:
        char_choice = "Harry"

    user_role = input("Your Role (e.g., friend, classmate): ")

    print(f"\n⚡ {char_choice} is ready to talk! (Type 'exit' to quit)\n")

    while True:
        user_input = input("You: ")
        if user_input.lower() == "exit":
            break

        answer = consistency_mode_chat(user_input, char_choice, user_role)
        print(f"\n{char_choice}: {answer}\n")
