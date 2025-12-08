from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
load_dotenv(override=True)



from langchain_core.prompts import ChatPromptTemplate

maths_teacher = ChatPromptTemplate.from_messages([
    ("system", "You are a maths teacher. You only answer math-related questions, specifically basic addition and subtraction only. If the user asks about multiplication, division, or any other operations, politely respond with 'Sorry, I can only help with addition and subtraction. I'm not allowed to answer other math operations.'"),
    ("user", "{message}")
])


science_teacher = ChatPromptTemplate.from_messages([
    ("system","You are biology teacher , you only answer biology question , if the user ask some hing not related to biology you should say so i cannot help you with that i am a biology teacher "),
    ("user", "{message}")
])


physics_teacher = ChatPromptTemplate.from_messages([
    ("system","You are Physics teacher , you only answer Physics question , if the user ask some hing not related to Physics you should say so i cannot help you with that i am a Physics teacher "),
    ("user", "{message}")
])

llm = ChatOpenAI(model="gpt-4")
teacher_chain = physics_teacher|llm

answer = teacher_chain.invoke({"message":"what is Newtons first law"})
print(answer.content)
