from pydantic import BaseModel, Field
from typing import List

class Reflection(BaseModel):
    missing:str = Field(description="Critiqueue of what is missing")
    superfluous:str = Field(description="Critiqueue of what is superfluous")



class AnswerQuestion(BaseModel):
    answer:str = Field(description="250 words details answer for the question")
    reflection:Reflection = Field(description="Your reflection on the initial answer.")
    search_quries :List[str] = Field(description="1-3 serch quries for researching improvements to address the critique of your current answer.")