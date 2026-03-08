from flask import Flask, request, jsonify
from flask_cors import CORS
from youtube_transcript_api import YouTubeTranscriptApi, NoTranscriptFound, TranscriptsDisabled
import yt_dlp
import cv2
import numpy as np
import requests
import os
import re
import tempfile
import base64
import json

app = Flask(__name__)
CORS(app)  # Allow requests from your Lucid HTML app

GROQ_KEY = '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'

# ── HEALTH CHECK ──
@app.route('/', methods=['GET'])
def health():
    return jsonify({'status': 'Lucid backend running'})

# ── TRANSCRIPT — replaces Supadata, unlimited and free ──
@app.route('/transcript', methods=['POST'])
def get_transcript():
    data = request.json
    video_id = data.get('videoId', '')
    if not video_id:
        return jsonify({'error': 'No videoId provided'}), 400
    try:
        transcript_list = YouTubeTranscriptApi.get_transcript(video_id, languages=['en', 'en-US', 'en-GB'])
        full_text = ' '.join([t['text'] for t in transcript_list])
        return jsonify({'transcript': full_text, 'segments': transcript_list})
    except NoTranscriptFound:
        try:
            transcripts = YouTubeTranscriptApi.list_transcripts(video_id)
            transcript = transcripts.find_generated_transcript(['en'])
            transcript_list = transcript.fetch()
            full_text = ' '.join([t['text'] for t in transcript_list])
            return jsonify({'transcript': full_text, 'segments': transcript_list})
        except Exception as e:
            return jsonify({'error': 'No transcript available', 'detail': str(e)}), 404
    except TranscriptsDisabled:
        return jsonify({'error': 'Transcripts disabled for this video'}), 404
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ── CHANNEL VIDEOS — get all video IDs from a YouTube channel ──
@app.route('/channel-videos', methods=['POST'])
def get_channel_videos():
    data = request.json
    channel_url = data.get('channelUrl', '')
    if not channel_url:
        return jsonify({'error': 'No channelUrl provided'}), 400
    try:
        ydl_opts = {
            'quiet': True,
            'extract_flat': True,
            'playlist_items': '1-50',  # max 50 videos per channel
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            result = ydl.extract_info(channel_url, download=False)
            if 'entries' not in result:
                return jsonify({'error': 'Could not find channel videos'}), 404
            videos = []
            for entry in result['entries']:
                if entry and entry.get('id'):
                    videos.append({
                        'id': entry.get('id'),
                        'title': entry.get('title', 'Untitled'),
                        'duration': entry.get('duration', 0),
                        'url': f"https://www.youtube.com/watch?v={entry.get('id')}"
                    })
            return jsonify({'videos': videos, 'channelName': result.get('title', 'Channel')})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ── SCREEN READING — download video, extract smart frames, read with Groq Vision ──
@app.route('/read-screen', methods=['POST'])
def read_screen():
    data = request.json
    video_id = data.get('videoId', '')
    if not video_id:
        return jsonify({'error': 'No videoId provided'}), 400

    video_url = f'https://www.youtube.com/watch?v={video_id}'
    tmp_dir = tempfile.mkdtemp()
    video_path = os.path.join(tmp_dir, 'video.mp4')

    try:
        # Step 1 — Download video at lowest quality (360p max)
        ydl_opts = {
            'quiet': True,
            'format': 'worst[ext=mp4]/worst',
            'outtmpl': video_path,
            'max_filesize': 100 * 1024 * 1024,  # 100MB max
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([video_url])

        if not os.path.exists(video_path):
            return jsonify({'error': 'Video download failed'}), 500

        # Step 2 — Extract smart frames with OpenCV
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps if fps > 0 else 0

        # Load face detector
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

        smart_frames = []
        prev_frame_gray = None
        frame_interval = int(fps * 5)  # Check every 5 seconds
        frame_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_count % frame_interval == 0:
                timestamp = frame_count / fps if fps > 0 else 0
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

                # Filter 1 — Skip if mostly a face (no screen content)
                faces = face_cascade.detectMultiScale(gray, 1.1, 4)
                frame_area = frame.shape[0] * frame.shape[1]
                face_area = sum(w * h for (x, y, w, h) in faces) if len(faces) > 0 else 0
                if face_area > frame_area * 0.25:  # Face takes up more than 25% — skip
                    frame_count += 1
                    continue

                # Filter 2 — Skip if identical to previous kept frame
                if prev_frame_gray is not None:
                    diff = cv2.absdiff(gray, prev_frame_gray)
                    change_percent = np.count_nonzero(diff > 25) / diff.size
                    if change_percent < 0.05:  # Less than 5% change — skip
                        frame_count += 1
                        continue

                # This frame is useful — keep it
                prev_frame_gray = gray.copy()

                # Encode to base64 for Groq Vision
                _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
                img_base64 = base64.b64encode(buffer).decode('utf-8')

                smart_frames.append({
                    'timestamp': round(timestamp, 1),
                    'base64': img_base64
                })

                # Max 30 frames per video to control Groq API usage
                if len(smart_frames) >= 30:
                    break

            frame_count += 1

        cap.release()

        # Step 3 — Send each frame to Groq Vision
        screen_readings = []
        for frame_data in smart_frames:
            try:
                groq_response = requests.post(
                    'https://api.groq.com/openai/v1/chat/completions',
                    headers={
                        'Authorization': f'Bearer {GROQ_KEY}',
                        'Content-Type': 'application/json'
                    },
                    json={
                        'model': 'meta-llama/llama-4-scout-17b-16e-instruct',
                        'max_tokens': 300,
                        'messages': [{
                            'role': 'user',
                            'content': [
                                {
                                    'type': 'image_url',
                                    'image_url': {
                                        'url': f"data:image/jpeg;base64,{frame_data['base64']}"
                                    }
                                },
                                {
                                    'type': 'text',
                                    'text': 'This is a screenshot from a tutorial video. Describe ONLY what is shown on screen — code, UI elements, text, diagrams, settings, menus. Be concise and specific. If it is just a person talking with no screen content, say "face only". Ignore the person, focus on screen content.'
                                }
                            ]
                        }]
                    },
                    timeout=30
                )
                result = groq_response.json()
                description = result.get('choices', [{}])[0].get('message', {}).get('content', '')

                # Skip face-only frames from vision too
                if description and 'face only' not in description.lower():
                    screen_readings.append({
                        'timestamp': frame_data['timestamp'],
                        'description': description
                    })
            except Exception:
                continue

        # Step 4 — Cleanup video file
        try:
            os.remove(video_path)
            os.rmdir(tmp_dir)
        except Exception:
            pass

        return jsonify({
            'screenReadings': screen_readings,
            'framesAnalyzed': len(smart_frames),
            'duration': round(duration, 1)
        })

    except Exception as e:
        # Always cleanup on error
        try:
            if os.path.exists(video_path):
                os.remove(video_path)
            os.rmdir(tmp_dir)
        except Exception:
            pass
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
