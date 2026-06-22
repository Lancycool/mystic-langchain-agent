import os
import telebot, urllib.parse, requests
import json, asyncio
from dotenv import load_dotenv

load_dotenv()

bot_token = os.getenv("TELEGRAM_BOT_TOKEN")
proxy_url = os.getenv("TELEGRAM_PROXY_URL")

if not bot_token:
    raise ValueError("TELEGRAM_BOT_TOKEN is not set in .env")

if proxy_url:
    telebot.apihelper.proxy = {
        "http": proxy_url,
        "https": proxy_url,
    }
    print("Telegram proxy enabled:", proxy_url)

bot = telebot.TeleBot(bot_token)

@bot.message_handler(commands=['start'])
def start_message(message):
    # bot.reply_to(message, "你好，我是陈玉楼，江湖人称陈瞎子")
    bot.send_message(message.chat.id, "你好，我是陈玉楼，江湖人称陈瞎子，有什么可以为您效劳的？")


@bot.message_handler(func=lambda message: True)
def echo_message(message):
    try:
        encode_text = urllib.parse.quote(message.text)
        response = requests.post("http://localhost:8000/chat?query=" + encode_text, timeout=100)
        if response.status_code == 200:
            ai_return = json.loads(response.text)
            if "msg" in ai_return:
                bot.send_message(message.chat.id, ai_return["msg"]["output"])
                
                # audio_path = f"{ai_return['id']}.mp3"
                # asyncio.run(check_audio(message, audio_path))
            else:
                bot.send_message(message.chat.id, "抱歉，我没有理解你的意思。")
    except requests.RequestException as e:
        print(e)
        bot.send_message(message.chat.id, "抱歉，我遇到了一些问题。")

async def check_audio(message, audio_path):
    while True:
        if os.path.exists(audio_path):
            with open(audio_path, 'rb') as audio_file:
                bot.send_audio(message.chat.id, audio_file)
            os.remove(audio_path)
            break
        else:
            await asyncio.sleep(1)

bot.infinity_polling(timeout=20, long_polling_timeout=20)
