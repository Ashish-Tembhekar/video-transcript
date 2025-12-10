import os
import torch
import whisper
from flask import Flask, render_template, request, redirect, url_for, send_from_directory, flash
from werkzeug.utils import secure_filename
import subprocess

app = Flask(__name__)
app.secret_key = 'supersecretkey'
UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024 * 1024  # 16 GB upload limit

@app.errorhandler(413)
def request_entity_too_large(error):
    flash('File too large! Please upload a file smaller than 16GB.')
    return redirect(url_for('index'))

# Global model variable
model = None

def get_model():
    global model
    if model is None:
        print(f"Loading Whisper model on CPU...")
        model = whisper.load_model("base", device="cpu")
    return model

def format_timestamp(seconds):
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    return f"{hours:02}:{minutes:02}:{secs:06.3f}"

def generate_vtt(result):
    vtt = "WEBVTT\n\n"
    for segment in result['segments']:
        start = format_timestamp(segment['start'])
        end = format_timestamp(segment['end'])
        text = segment['text'].strip()
        vtt += f"{start} --> {end}\n{text}\n\n"
    return vtt

@app.after_request
def add_header(response):
    response.headers['Cross-Origin-Opener-Policy'] = 'same-origin'
    response.headers['Cross-Origin-Embedder-Policy'] = 'require-corp'
    return response

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return {"status": "error", "message": "No file part"}, 400
    
    file = request.files['file']
    filename = secure_filename(request.form.get('filename', file.filename))
    chunk_index = int(request.form.get('chunk_index', 0))
    is_last = request.form.get('is_last') == 'true'
    
    # Use a temp naming convention for chunks or direct append
    # We will append directly to the target audio path
    audio_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    
    try:
        if chunk_index == 0:
            # Create/Overwrite file
            file.save(audio_path)
        else:
            # Append
            with open(audio_path, 'ab') as f:
                f.write(file.read())
        
        if not is_last:
            return {"status": "success", "message": "Chunk received"}
        
        # If last, proceed to transcription
        base_name = os.path.splitext(filename)[0]
        vtt_path = os.path.join(app.config['UPLOAD_FOLDER'], f"{base_name}.vtt")
        
        # Transcribe
        print(f"Transcribing {audio_path}...")
        m = get_model()
        result = m.transcribe(audio_path)
        
        # Save VTT
        vtt_content = generate_vtt(result)
        with open(vtt_path, 'w', encoding='utf-8') as f:
            f.write(vtt_content)
        
        return {"status": "success", "vtt_url": url_for('uploaded_file', filename=f"{base_name}.vtt"), "filename": filename}
            
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {"status": "error", "message": str(e)}, 500

@app.route('/player/<filename>')
def player(filename):
    base_name = os.path.splitext(filename)[0]
    return render_template('player.html', video_file=filename, subtitle_file=f"{base_name}.vtt")

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

@app.route('/download/<filename>')
def download_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename, as_attachment=True)

if __name__ == '__main__':
    # Preload model check
    try:
        if torch.cuda.is_available():
            print("CUDA is available. Using GPU.")
        else:
            print("CUDA NOT available. Using CPU.")
    except:
        pass
    app.run(host='0.0.0.0', debug=True, port=5000)
