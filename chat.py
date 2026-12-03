import os
import sys


def main():
    if not os.environ.get("OPENAI_API_KEY", "").strip():
        print("Set OPENAI_API_KEY before starting the chatbot.", file=sys.stderr)
        return 1

    try:
        from openai import APIConnectionError, APIStatusError, OpenAI
    except ModuleNotFoundError as error:
        if error.name != "openai":
            raise
        print("Install dependencies with python -m pip install -r requirements.txt.", file=sys.stderr)
        return 1

    model = os.environ.get("OPENAI_MODEL") or "gpt-5.4-mini"
    history = []
    print("Type /reset to clear the conversation or /quit to exit.")

    with OpenAI(timeout=30.0) as client:
        try:
            while True:
                message = input("You: ").strip()
                if not message:
                    continue
                if message == "/quit":
                    return 0
                if message == "/reset":
                    history.clear()
                    print("Conversation cleared.")
                    continue

                user_turn = {"role": "user", "content": message}
                try:
                    response = client.responses.create(
                        model=model, input=[*history, user_turn], store=False
                    )
                except APIConnectionError:
                    print("Could not reach the OpenAI API. Try again.", file=sys.stderr)
                    continue
                except APIStatusError as error:
                    print(f"OpenAI API request failed (HTTP {error.status_code}).", file=sys.stderr)
                    continue

                reply = response.output_text.strip()
                if not reply:
                    print("The model returned no text. Try again.", file=sys.stderr)
                    continue

                print(f"Bot: {reply}")
                history.extend([user_turn, {"role": "assistant", "content": reply}])
        except (EOFError, KeyboardInterrupt):
            print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
