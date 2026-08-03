from app.chroma_client import collection, insert_in_db

result = collection.query(
    query_texts=["I want to book a fight tell me the proces for booking", "What will happen if I cancel?"]
)

print(result)
