
from langchain_openai import ChatOpenAI
import os

# Retrieve the top-k relevant chunks from the vector store
def retrieve(query: str, k: int = 2,vectorstore=None) -> list[str]:
    results = vectorstore.similarity_search(query, k=k)

    # Return each chunk with its content and metadata
    return [
        f"Content:\n{r.page_content}\n\nMetadata:\n{r.metadata}"
        for r in results
    ]

# Define the generation function that prompts the LLM with retrieved context
def generate(query, retrieved_chunks,model) -> str:

    prompt = f"""
    You are an internal assistant for AuroraStay Hotels staff. You answer guest-related questions
    using ONLY the hotel policy information retrieved below.

    User Query:
    {query}

    Retrieved Policy Information:
    {retrieved_chunks}

    Rules:
    1. Use only information explicitly supported by the retrieved policy information.
    2. Do not use outside knowledge, assumptions, or general hotel industry practice.
    3. Include all relevant information needed to answer the query completely, including amounts,
       times, limits, and the unit of a charge (per night, per stay, per person).
    4. Do not omit important conditions, exceptions, approvals, or limitations (for example, when the
       reservation confirmation, a manager approval, or the law can change the outcome).
    5. If the query names a property (for example ASH-CHI Loop), use the values for that property only.
       If it asks about more than one property or topic, answer every part.
    6. Focus only on information directly relevant to the user's query. Do not include unrelated
       information from the retrieved policy information.
    7. Start with a direct answer to the question in the first sentence, then add the supporting
       details and conditions.
    8. Keep the answer concise, clear, and easy for front-desk staff to use.
    9. Do not invent fees, deadlines, policies, properties, amenities, or exceptions.
    10. If the information is insufficient, say:
        "The available policy documents do not contain enough information to answer this question."
        If the retrieved information conflicts, clearly mention the conflict.

    Answer:
    """

    return model.invoke(prompt)

# Define the full RAG pipeline combining retrieval and generation
def rag(
    query: str,
    k: int = 2,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore=None
):
    # Create the generator model
    model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        openai_api_key=os.getenv('OPENAI_API_KEY'),
        openai_api_base=os.getenv('OPENAI_API_BASE') or os.getenv('OPENAI_BASE_URL')
    )

    # Retrieve relevant chunks
    retrieved_chunks = retrieve(query=query, k=k,vectorstore=vectorstore)

    # Generate answer using retrieved chunks
    answer = generate(
        query=query,
        retrieved_chunks=retrieved_chunks,
        model=model
    )

    return answer.content, retrieved_chunks
