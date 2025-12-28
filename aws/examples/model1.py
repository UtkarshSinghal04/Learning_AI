import boto3
import json
import re

# Initialize the Bedrock Runtime client
client = boto3.client('bedrock-runtime')

PS = "Koko loves to eat bananas. There are n piles of bananas, the ith pile has piles[i] bananas. The guards have gone and will come back in h hours.Koko can decide her bananas-per-hour eating speed of k. Each hour, she chooses some pile of bananas and eats k bananas from that pile. If the pile has less than k bananas, she eats all of them instead and will not eat any more bananas during this hour.Koko likes to eat slowly but still wants to finish eating all the bananas before the guards return.Return the minimum integer k such that she can eat all the bananas within h hours."

# Model ID
model_id = 'openai.gpt-oss-20b-1:0'
question = f"So u have 2 task : first write an efficient code on {PS} and name the question in 2-5 words and name it as QuestionName "

# Create the request body
native_request = {
  "model": model_id, # You can omit this field
  "messages": [
    {
      "role": "system",
      "content": "You are a helpful assistant."
    },
    {
      "role": "assistant", 
      "content": "Hello! How can I help you today?"
    },
    {
      "role": "user",
      "content": question
    }
  ],
  "max_completion_tokens": 500,
  "temperature": 0.7,
  "top_p": 0.9,
}

# Make the InvokeModel request
response = client.invoke_model(
    modelId=model_id,
    body=json.dumps(native_request)
)

# Parse and print the message for each choice in the chat completion
response_body = json.loads(response['body'].read().decode('utf-8'))
raw_response = response_body["choices"][0]["message"]["content"]
final_answer = raw_response.split("</reasoning>")[-1].strip()

def extract_question_name(text: str) -> str | None:
    match = re.search(r"\*\*QuestionName:\*\*\s*(.+)", text)
    return match.group(1).strip() if match else None

question_name = extract_question_name(final_answer)
print(question_name)
