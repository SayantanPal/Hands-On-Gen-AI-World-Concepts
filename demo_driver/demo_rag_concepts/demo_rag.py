from rag.rag_core import embedder
from gen_ai_core import Prompt, RawLLM, LangChainLLM
from config import data_dir, banner, event_banner
from langchain_core.prompts import ChatPromptTemplate
import chromadb

embedding_model = embedder.get_embedder_model(kind="huggingface")
client = chromadb.Client()
vector_db_collection = client.create_collection("demo_trip_tips", metadata={"hnsw:space": "cosine"})

# =============================================================================
# DEMO DOCUMENT CORPUS
# =============================================================================
# Sample Doc Knowledge Base for trip advisor
TRIP_TRAVEL_DOC_KB = [
    {"id": "trip-cost",     "text": "Trip cost per person = travel + stay share + daily spend x nights.",                                                                                       "meta": {"topic": "money"}},
    {"id": "rooms",         "text": "One room fits 2 people, so rooms needed = people / 2, rounded up. Stay share = rooms x room price x nights / people.",                                     "meta": {"topic": "money"}},
    {"id": "beach",         "text": "Beach trips (Goa, Gokarna, Pondicherry): best November-February. In the monsoon many beach shacks and water sports close.",                                "meta": {"topic": "trip_type"}},
    {"id": "hills",         "text": "Hill trips (Coorg, Ooty, Manali): best March-June and October. Avoid July-August: heavy rain and landslides block hill roads.",                            "meta": {"topic": "trip_type"}},
    {"id": "heritage",      "text": "Heritage trips (Hampi, Jaipur): old temples, forts and palaces. Best October-March; April-May afternoons cross 40°C, explore early in the morning.",       "meta": {"topic": "trip_type"}},
    {"id": "adventure",     "text": "Adventure trips (Rishikesh, Dandeli): river rafting runs October-June and closes in the monsoon.",                                                         "meta": {"topic": "trip_type"}},
    {"id": "book-early",    "text": "Book trains and flights 30-60 days early; prices often double in the last week.",                                                                          "meta": {"topic": "travel_tip"}},
    {"id": "weekdays",      "text": "Weekday stays are often 20-30% cheaper than weekends.",                                                                                                    "meta": {"topic": "travel_tip"}},
    {"id": "buffer",        "text": "Keep a 10% buffer on top of the total for surprises like a cab surge or a missed bus.",                                                                    "meta": {"topic": "travel_tip"}},
    {"id": "pack",          "text": "Mountain weather changes fast: carry a rain jacket and warm layers even in summer.",                                                                       "meta": {"topic": "travel_tip"}},
    {"id": "splitting",     "text":  "Split shared costs (stay, cabs, fuel) equally. Personal shopping is never split.",                                                                        "meta": {"topic": "money"}},
    {"id": "long-weekend",  "text": "Long weekends and New Year push Goa prices up sharply; book early or pick Gokarna instead.",                                                               "meta": {"topic": "travel_tip"}},
    {"id": "overnight",     "text": "Overnight buses and trains save the cost of one night's stay.",                                                                                            "meta": {"topic": "travel_tip"}},
    {"id": "big-group",     "text":  "Groups bigger than 6: a villa or homestay is usually cheaper than many hotel rooms.",                                                                     "meta": {"topic": "travel_tip"}},
]


# TRIP_TRAVEL_DOC_KB_2 = [
#     ("trip-cost",  "Trip cost per person = travel + stay share + daily spend x nights.", {"topic": "money"}),
#     ("rooms",      "One room fits 2 people, so rooms needed = people / 2, rounded up. Stay share = rooms x room price x nights / people.", {"topic": "money"}),
#     ("beach",      "Beach trips (Goa, Gokarna, Pondicherry): best November-February. In the monsoon many beach shacks and water sports close.", {"topic": "trip_type"}),
#     ("hills",      "Hill trips (Coorg, Ooty, Manali): best March-June and October. Avoid July-August: heavy rain and landslides block hill roads.", {"topic": "trip_type"}),
#     ("heritage",   "Heritage trips (Hampi, Jaipur): old temples, forts and palaces. Best October-March; April-May afternoons cross 40°C, explore early in the morning.", {"topic": "trip_type"}),
#     ("adventure",  "Adventure trips (Rishikesh, Dandeli): river rafting runs October-June and closes in the monsoon.", {"topic": "trip_type"}),
#     ("book-early", "Book trains and flights 30-60 days early; prices often double in the last week.",                  {"topic": "travel_tip"}),
#     ("weekdays",   "Weekday stays are often 20-30% cheaper than weekends.",                                            {"topic": "travel_tip"}),
#     ("buffer",     "Keep a 10% buffer on top of the total for surprises like a cab surge or a missed bus.",            {"topic": "travel_tip"}),
#     ("pack",       "Mountain weather changes fast: carry a rain jacket and warm layers even in summer.",               {"topic": "travel_tip"}),
# ]

# =============================================================================
# Way - A. INDEXING AND EMBEDDING SRC DOC INTO VECTOR DB
# =============================================================================
def index_sample_trip_knowledge_base_src_doc_into_vector_db(docs: list[dict] = TRIP_TRAVEL_DOC_KB):
    event_banner("Embedding and storing documents in Vector DB")

    vector_db_collection.add(
        ids=[doc["id"] for doc in docs], # [id for id, text, meta in TRIP_TRAVEL_DOC_KB_2]
        embeddings=embedding_model.embed_documents([d["text"] for d in docs]), # embed.embed_documents([text for id, text, meta in TRIP_TRAVEL_DOC_KB_2]) # embedding vectors
        documents=[doc["text"] for doc in docs], # [text for id, text, meta in TRIP_TRAVEL_DOC_KB_2]
        metadatas=[doc["meta"] for doc in docs], # [meta for id, text, meta in TRIP_TRAVEL_DOC_KB_2]
    )
    print(f"Trip Knowledge Base Collection has {vector_db_collection.count()} documents\n")

# Uses Vector DB to search and perform vector similarity on query embedding
# source doc embedding vector are precomputed and stored in vector DB using index_sample_trip_knowledge_base_src_doc_into_vector_db
# executing index_sample_trip_knowledge_base_src_doc_into_vector_db prior to executing this method is a MUST for loading source doc embedding vectors into vector db
def top_k_retrieve_trip_chunk_from_vector_db(question_query: str, k: int = 3, where: dict | None = None)-> list[str]:
    """Find the n tips closest in meaning to `query`.

    where = optional metadata filter, e.g. {"topic": "money"}
            means "only look on the money shelf".
    """
    qv = embedding_model.embed_query(question_query)
    kwargs = {"query_embeddings": [qv], "n_results": k}
    if where:
        kwargs["where"] = where
    results = vector_db_collection.query(**kwargs)
    return results["documents"][0] # return "\n".join(f"- {chunk}" for chunk in results["documents"][0])

# =============================================================================
# Way - B. INDEXING AND CREATING EMBEDDING SRC DOC TEMPORARILY IN VARIABLES
# =============================================================================
def index_src_documents_from_kb(files: list[str] = [data_dir / "refund_policy_2025.md", data_dir / "delivery_and_shipping.md"]):
    event_banner("Index Source Document")
    chunks = []
    for f in files:
        text = open(f, encoding="utf-8").read()
        # naive chunking: one chunk per paragraph (blank-line separated)
        chunks += [p.strip() for p in text.split("\n\n") if len(p.strip()) > 40]

    src_doc_embedding_vectors = embedding_model.embed_documents(chunks)           # shape: (number_of_chunks, dimensions)
    print(f"Indexed {len(chunks)} chunks with {embedding_model.name} -> matrix {src_doc_embedding_vectors.shape}")
    return src_doc_embedding_vectors, chunks


# on the fly receive source doc embedding vector
# and perform vector similarity on the fly on query embedding
def retrieve_doc_chunks_for_query(question_query: str, src_doc_embedding_vectors, chunks, top_k:int = 3):
    event_banner("Retrieve Document Chunks")
    import numpy as np
    query_embedding_vector = embedding_model.embed_query(question_query) # same model as the documents!
    scores = src_doc_embedding_vectors @ query_embedding_vector  # cosine similarity (vectors have length 1)
    top_k_retrievals = np.argsort(-scores)[:top_k]
    print(f"Query vector for '{question_query}': {query_embedding_vector[:5]}... (length {len(query_embedding_vector)})")
    print(f"Top {top_k} matching chunks: {top_k_retrievals}")
    top_k_chunks = [chunks[i] for i in top_k_retrievals]
    print(f"\nQuestion: {question_query}\n\nTop {top_k} chunks:")
    for rank, idx in enumerate(top_k_retrievals, start=1):
        print(f"  {rank}. score={scores[idx]:.3f} {' '.join(chunks[idx].split())[:110]}...")
    return top_k_chunks


# =============================================================================
# AUGMENT
# =============================================================================
def get_augmented_sys_prompt_from_retrieved_chunks_with_user_query_prompt(question_query: str, top_k_chunks: list[str]):
    event_banner("Augment Prompt with Retrieved Chunks")
    retrieved_context = "\n\n".join(f"[S{r}] {chunk}" for r, chunk in enumerate(top_k_chunks, start=1))
    retrieved_rag_context = f"Context:\n{retrieved_context}"
    return Prompt(
                    role="a helpful assistant",
                    task = ("Answer the question using ONLY the sources below. "
                            "Cite sources like [S1]. "
                            "If the answer is not in the sources, say you don't know."),
                    rag_context=f"If the answer is not in the given context, say you don't know. {retrieved_rag_context}",
                    user_query=question_query
            )

def get_augmented_trip_planner_advisor_sys_prompt_from_retrieved_chunks_with_user_query_prompt(question_query: str, top_k_chunks: list[str]):
    event_banner("Trip Planner/Advisor: Augment Prompt with Retrieved Chunks")
    retrieved_context = "\n\n".join(f"[S{r}] {chunk}" for r, chunk in enumerate(top_k_chunks, start=1))
    retrieved_rag_context = f"Context:\n{retrieved_context}"
    return ChatPromptTemplate.from_messages(
                                                [
                                                    ("system", Prompt(
                                                                    role = "a trip planner for a group of friends. Give advice on this trip plan.",
                                                                    task = (
                                                                        "Answer the question using ONLY the sources below.\n"
                                                                        "Cite sources like [S1].\n"
                                                                        "If the answer is not in the sources, say you don't know."
                                                                    ),
                                                                    rag_context=f"If the answer is not in the given context, say you don't know.\n Relevant travel tips: {retrieved_rag_context}",
                                                                ).get_base_system_prompt()
                                                    ),
                                                    ("human",  question_query)
                                                ]
    )

# =============================================================================
# RAG DEMO
# =============================================================================
def generate_trip_planner_advisor_response(llm: LangChainLLM, trip_explain_sys_and_usr_prompt: Prompt, trip_user_data):
    event_banner("Generate Trip Planner Answer Response via LC SDK from Augmented Prompt")

    # Render the template with the actual trip data so the print shows what the LLM will see,
    # not the raw LangChain template object (which is unreadable noise).
    rendered_messages = trip_explain_sys_and_usr_prompt.format_messages(**trip_user_data)
    readable_prompt = "\n".join(f"[{m.type.upper()}] {m.content}" for m in rendered_messages)

    print("\n----- PROMPT SENT TO THE LLM -----\n" + readable_prompt + "\n----------------------------------")
    ans_response = llm.chain(trip_explain_sys_and_usr_prompt).invoke(trip_user_data)

    print(f"\n----- LLM Generated answer based on the prompt:-----\n{readable_prompt}\n\nLLM Response:\n{ans_response}")


def generate_llm_ans_response_from_augmented_prompt(llm: RawLLM, augmented_prompt: Prompt):
    event_banner("Generate LLM Answer Response via RawLLM SDK from Augmented Prompt")
    # Here you would typically call a language model API to generate the answer
    # For demonstration purposes, we'll just return a placeholder response
    print("\n----- PROMPT SENT TO THE LLM -----\n" + str(augmented_prompt) + "\n----------------------------------")
    ans_response = llm.generate_response_content(augmented_prompt)

    print(f"\n----- LLM Generated answer based on the prompt:-----\n{augmented_prompt}\n\nLLM Response:\n{ans_response.text}")
    print(f"({ans_response.latency_ms:.0f} ms, {ans_response.input_tokens} in / {ans_response.output_tokens} out)")


def retrieve_augment_generate_sample():
    event_banner("RAG SAMPLE DEMO WITHOUT USING VECTOR DB")
    src_doc_embedding_vectors, all_doc_chunks = index_src_documents_from_kb(files=[data_dir / "refund_policy_2025.md", data_dir / "delivery_and_shipping.md"])
    import sys
    question_query = sys.argv[1] if len(sys.argv) > 1 else "How many days do I have to return a mobile phone?"
    retrieved_top_k_chunks = retrieve_doc_chunks_for_query(question_query, src_doc_embedding_vectors, all_doc_chunks)
    augmented_prompt = get_augmented_sys_prompt_from_retrieved_chunks_with_user_query_prompt(question_query, retrieved_top_k_chunks)
    generate_llm_ans_response_from_augmented_prompt(RawLLM(), augmented_prompt)

def retrieve_augment_generate_trip_advise():
    event_banner("RAG TRIP ADVISOR THEMED DEMO USING VECTOR DB")
    index_sample_trip_knowledge_base_src_doc_into_vector_db()
    queries = [
        "Where should I go to see the sea in winter?",
        "Is it safe to go to the mountains in the rainy season?",
        "How do we split hotel rooms between friends?",
        "how do we split the cost?"
    ]

    question_query = ("Place: {place} ({trip_type}) | Month: {month}\n"
                      "Friends: {people} | Nights: {nights} | Budget per person: ₹{budget_per_person}\n"
                      f"{queries[3]}")
    retrieved_top_k_chunks = top_k_retrieve_trip_chunk_from_vector_db(question_query, where={"topic": "money"})
    augmented_prompt = get_augmented_trip_planner_advisor_sys_prompt_from_retrieved_chunks_with_user_query_prompt(question_query, retrieved_top_k_chunks)
    generate_trip_planner_advisor_response(llm = LangChainLLM(),
                                           trip_explain_sys_and_usr_prompt = augmented_prompt,
                                           trip_user_data={
                                                               "place":             "Manali",
                                                               "trip_type":         "Hills",
                                                               "month":             "July",
                                                               "people":            3,
                                                               "nights":            4,
                                                               "budget_per_person": 20000
                                                            }
                                           )



# Run with:  uv run --active python demo_driver/demo_rag_concepts/demo_rag.py
if __name__ == "__main__":
    banner("RAG Demo")
    retrieve_augment_generate_sample()
    retrieve_augment_generate_trip_advise()