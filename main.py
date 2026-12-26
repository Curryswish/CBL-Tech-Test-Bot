import os
import cv2
import base64
from datetime import datetime
from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage
from memory import save_memory, retrieve_memory

llm = ChatOllama(
    model = "gemma4:e2b",
    temperature = 0.1
)

# short-term memory

history = []

# if asked for time
def current_datetime():
    return datetime.now()

def ask_time():
    return "The date and time is currently " + str(current_datetime())

def chat(user_input):
    current_time = current_datetime()

    messages = [
        SystemMessage(
            # additional requirement(page 2; intent understanding) for all prompts
            content=f"The date and time is currently {str(current_time)}"
        )
    ]

    messages.extend(history)
    messages.append(HumanMessage(content=user_input))

    response = llm.invoke(messages)

    history.append(HumanMessage(content=user_input))
    history.append(response)

    # just last 5 convos
    if len(history) > 10:
        history.pop(0)
        history.pop(0)

    return response.content
# camera
def camera():
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        return "ACCESS DENIED!"

    ret, frame = camera.read()
    camera.release()

    if not ret:
        return "Unable to capture image; try again."

    success, image = cv2.imencode(".jpg", frame)

    if not success:
        return "Unable to process image."

    image_data = base64.b64encode(image.tobytes()).decode("utf-8")

    message = HumanMessage(
    content=[
        {"type": "text", "text": "User has given an image.Please analyze and describe it."},
        {
            "type": "image",
            "base64": image_data,
            "mime_type": "image/jpeg"
        }
    ]
)

    current_time = current_datetime()

    response = llm.invoke([
    SystemMessage(content=f"The date and time is currently {str(current_time)}"),
    message
])

    return response.content
# intent classification

def intent_classifier(user_input):
    current_time = current_datetime()

    messages = [
        SystemMessage(
            # additional requirement(page 2; intent understanding) for all prompts
            content = (
                f"The date and time is currently {str(current_time)}. "
                "Categorize user input into one of these intent categories: "
                "chat(general conversation, calculations, explanations), "
                "ask_time(only when the user explicitly asks for the current day or time. Any other questions regarding dates or facts or events should be handled with the chat function), "
                "memory_write(when asked to remember or save info), "
                "memory_read(when asked about previously saved information, like preferences or facts that may have been saved in previous messages. Interests, experiences, and hobbies are also included even if they do not explicitly mention memory.), "
                "camera_request(when asked to use the camera). "
                "Only return me the intent category(omit anything in parentheses)"
            )
        ),
        HumanMessage(content=user_input)
    ]
    response = llm.invoke(messages)
    return response.content.strip().lower()

# 4. System controller

def get_intent(user_input):
    intent = intent_classifier(user_input)
    print("\033[1;97mIntent:\033[0m", intent)

    if str(intent) == "chat":
        return chat(user_input)
    elif str(intent) == "ask_time":
        return ask_time()
    elif str(intent) in {"memory_write"}:
        response = "I'll remember that."
        save_memory(f"Input: {user_input} Bot: {response}")
        return response
    elif str(intent) in {"memory_read"}:
        memories = retrieve_memory(user_input)
        current_time = current_datetime()

        messages = [
            SystemMessage(content=f"""The date and time is currently {str(current_time)}.
                           Answer the question provided in the input using the saved memories below and the conversation history.
                            Saved Memories: {memories}
                            If no interconnected memories are present, explicitly state that the info might have been lost or not stored at all. 
                            Don't just make up memories, especially because the existing ones are loosely connected to the question. """),
        ]
        messages.extend(history)
        messages.append(HumanMessage(content=user_input))
        response = llm.invoke(messages)
        # memory_reading for short term memory
        history.append(HumanMessage(content=user_input))
        history.append(response)

        if len(history) > 10:
            history.pop(0)
            history.pop(0)

        return response.content

        
    elif str(intent) in {"camera_request"}:
        return camera()
    else:
        return "Invalid Request"

def main():
    print("\033[1;97mCBL Tech-Test Bot\033[0m")
    print("\033[1;97mType quit to quit\033[0m")

    while True:
        user_input = input("\033[1;97mYou:\033[0m ")
        if user_input.lower() == "quit":
            break
        else:
            print("\033[1;97mGemma 4:\033[0m", get_intent(user_input))

if __name__ == "__main__":
    main()
