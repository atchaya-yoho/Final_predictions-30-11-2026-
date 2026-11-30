import requests

url = "https://jsonplaceholder.typicode.com"

# GET request-first 5 users
response = requests.get(url + "/users")

users = response.json()

print("User Details:")

for user in users[:5]:
    print(user["id"], "-", user["name"], "-", user["email"])


# POST request-here I Create a new post
data = {
    "title": "My First Post",
    "body": "Learning REST API using Python",
    "userId": 1
}

response = requests.post(url + "/posts", json=data)

print("\nPOST:", response.status_code, ", id:", response.json()["id"])


# PUT request-Update the full post
data = {
    "id": 1,
    "title": "Updated Post",
    "body": "This is updated content",
    "userId": 1
}

put_response = requests.put(url + "/posts/1", json=data)


# PATCH request
data = {
    "title": "Changed Title"
}

patch_response = requests.patch(url + "/posts/1", json=data)


# DELETE request
delete_response = requests.delete(url + "/posts/1")

print("PUT:", put_response.status_code,
      "| PATCH:", patch_response.status_code,
      "| DELETE:", delete_response.status_code)


# GET request-Check wrong post ID
response = requests.get(url + "/posts/9999")

if response.status_code == 404:
    print("GET /posts/9999 -> 404 Not found")


# status codes
def explain_status(code):

    if code == 200:
        return "OK - Request successful"

    elif code == 201:
        return "Created - New data created"

    elif code == 400:
        return "Bad Request - Invalid request"

    elif code == 401:
        return "Unauthorized - Login required"

    elif code == 404:
        return "Not Found - Data not found"

    elif code == 500:
        return "Internal Server Error"

    else:
        return "Unknown status code"


print("\nStatus Code Messages:")

for code in [200, 201, 400, 401, 404, 500]:
    print(code, "-", explain_status(code))