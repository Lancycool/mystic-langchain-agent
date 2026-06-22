import os
from pathlib import Path
from xml.sax.saxutils import escape

import requests
from dotenv import load_dotenv


load_dotenv()


def require_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise ValueError(f"{name} is not set in .env")
    return value.strip().strip('"').strip("'")


def speech_config() -> tuple[str, str]:
    key = require_env("TTS_API_KEY")
    region = os.getenv("TTS_REGION", "japanwest").strip().strip('"').strip("'")
    return key, region


def print_response(label: str, response: requests.Response) -> None:
    print(f"[{label}] status_code:", response.status_code)
    print(f"[{label}] url:", response.url)
    print(f"[{label}] response:", response.text[:500])


def mask_key(key: str) -> str:
    if len(key) <= 12:
        return "*" * len(key)
    return f"{key[:6]}...{key[-6:]}"


def test_voices_list_with_key() -> None:
    key, region = speech_config()
    url = f"https://{region}.tts.speech.microsoft.com/cognitiveservices/voices/list"
    response = requests.get(
        url,
        headers={"Ocp-Apim-Subscription-Key": key},
        timeout=15,
    )
    print_response("voices with key", response)
    response.raise_for_status()


def get_token() -> str:
    key, region = speech_config()
    url = f"https://{region}.api.cognitive.microsoft.com/sts/v1.0/issueToken"
    print("region:", region)
    print("key:", mask_key(key))
    print("token_url:", url)
    response = requests.post(
        url,
        headers={"Ocp-Apim-Subscription-Key": key},
        timeout=15,
    )
    print_response("token", response)
    response.raise_for_status()
    return response.text


def get_authorization() -> str:
    token = get_token()
    return f"Bearer {token}"


def test_voices_list_with_token(token: str) -> None:
    _, region = speech_config()
    url = f"https://{region}.tts.speech.microsoft.com/cognitiveservices/voices/list"
    response = requests.get(
        url,
        headers={"Authorization": f"Bearer {token}"},
        timeout=15,
    )
    print_response("voices with token", response)
    response.raise_for_status()


def get_voice(text: str, uid: str) -> Path:
    token = get_token()
    _, region = speech_config()
    voice_name = os.getenv("TTS_VOICE_NAME", "zh-CN-YunzeNeural").strip()
    url = f"https://{region}.tts.speech.microsoft.com/cognitiveservices/v1"
    ssml = f"""<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" xml:lang="zh-CN">
    <voice name="{voice_name}">{escape(text)}</voice>
</speak>"""
    response = requests.post(
        url,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/ssml+xml",
            "X-Microsoft-OutputFormat": "audio-16khz-32kbitrate-mono-mp3",
            "User-Agent": "LangChainTTS",
        },
        data=ssml.encode("utf-8"),
        timeout=30,
    )
    print_response("tts", response)
    response.raise_for_status()

    output_dir = Path("voices")
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / f"{uid}.mp3"
    output_path.write_bytes(response.content)
    print("saved:", output_path)
    return output_path


if __name__ == "__main__":
    try:
        authorization = get_authorization()
    except requests.HTTPError:
        print("Failed to get Authorization token. Check that TTS_API_KEY belongs to a Speech resource in TTS_REGION.")
        raise

    token = authorization.removeprefix("Bearer ")
    print("authorization preview:", authorization[:27], "...", "length:", len(token))

    try:
        test_voices_list_with_key()
    except requests.HTTPError as exc:
        print("voices list with key failed:", exc)

    test_voices_list_with_token(token)
    get_voice("你好，世界！", "1")
