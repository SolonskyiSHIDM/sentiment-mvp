import requests

print(f'API status: {requests.get("http://127.0.0.1:8000/health").json()}\n\n')

tests = [
    "Дуже сподобалось, швидка доставка",
    "Жахливо, більше тут не замовлятиму",
    "Нормально, але ціна зависока"
]
for t in tests:
    r = requests.post("http://127.0.0.1:8000/predict", json={"text": t}).json()
    print(t, "->", r)