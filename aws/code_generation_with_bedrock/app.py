import boto3
import botocore.config
import json
import re

def extract_question_name(text: str) -> str | None:
    match = re.search(r"\*\*QuestionName:\*\*\s*(.+)", text)
    return match.group(1).strip() if match else None

def code_generate_using_bedrock(problem_statement: str, language: str) -> str:
    native_request = {
    "model": 'openai.gpt-oss-120b-1:0',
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
        "content": f"Do 2 tasks: write an efficient and correct code for {problem_statement} in {language} and name the question in 2-5 words and name it as QuestionName"
        }
    ],
    "max_completion_tokens": 500,
    "temperature": 0.7,
    "top_p": 0.9,
    }

    try:
        client = boto3.client("bedrock-runtime", region_name = "us-east-1", config = botocore.config.Config(read_timeout=300, retries={'max_attempts':3}))
        response = client.invoke_model(modelId='openai.gpt-oss-120b-1:0',body=json.dumps(native_request))
        response_body = json.loads(response['body'].read().decode('utf-8'))
        code = response_body["choices"][0]["message"]["content"].split("</reasoning>")[-1].strip()
        question_name = extract_question_name(code)
        print(code)
        return code, question_name
    except Exception as e:
        print(f"Error generating the blog:{e}")
        return None, None
    
def save_code_s3(s3_key, s3_bucket, code):
    s3 = boto3.client('s3')

    try:
        s3.put_object(Bucket=s3_bucket, Key = s3_key, Body = code)
        print("code saved to s3")
    except Exception as e:
        print(f"Error when saving the code to s3 due to {e}")

def lambda_handler(event, context):
    event = json.loads(event['body'])
    problem_statement = event['problem_statement']
    language = event['language']

    code, question_name = code_generate_using_bedrock(problem_statement=problem_statement, language=language)

    if code and question_name:
        s3_key = f"codes/{question_name}.md"
        s3_bucket = 'aws-bedrock-generated-code'
        save_code_s3(s3_key=s3_key, s3_bucket=s3_bucket, code = code)
    else:
        print("no code was generated")

    return{
        'statusCode':200,
        'body' :json.dumps('Code generation is completed')
    }
