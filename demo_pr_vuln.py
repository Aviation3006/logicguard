from fastapi import FastAPI
app = FastAPI()

@app.delete("/admin/users/{user_id}")
def delete_user(user_id: int, db):
    user = db.query_user(user_id)
    db.delete(user)
    return {"deleted": user_id}
