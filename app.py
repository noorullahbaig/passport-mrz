"""Loopback-only HTTP application for in-memory PDF and image uploads."""
from dataclasses import replace
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
import json
import os
from pipeline import Config, NeuralDetector, extract, InputError, ProcessingError

ROOT = Path(__file__).resolve().parent
BUILD = sha256(b''.join(
    (ROOT / path).read_bytes()
    for path in ('app.py', 'pipeline.py', 'fast_mrz.py', 'static/app.js', 'static/index.html')
)).hexdigest()[:8]
CFG = Config(ocrb_dir=os.environ.get('MRZ_OCRB_DIR') or None)
UPLOAD_TYPES = frozenset((
    'application/pdf', 'application/octet-stream', 'image/jpeg', 'image/png',
    'image/webp', 'image/tiff', 'image/bmp', 'image/x-ms-bmp', 'image/gif',
    'image/heic', 'image/heif',
))

class Handler(BaseHTTPRequestHandler):
    timeout = 30

    def log_message(self, *args): pass
    def send(self, status, body, content_type):
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Referrer-Policy','no-referrer')
        self.send_header('Content-Security-Policy',"default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        try:
            self.end_headers()
            self.wfile.write(body)
        except (ConnectionError, TimeoutError):
            self.close_connection = True
    def respond(self, status, obj): self.send(status,json.dumps(obj).encode(),'application/json; charset=utf-8')
    def local(self):
        return self.headers.get('Host') in ('127.0.0.1:8765','localhost:8765')
    def do_GET(self):
        if not self.local(): return self.respond(403,{'message':'Use the local application address.'})
        assets={'/':('index.html','text/html; charset=utf-8'),'/style.css':('style.css','text/css; charset=utf-8'),'/app.js':('app.js','text/javascript; charset=utf-8')}
        if self.path=='/api/status':
            return self.respond(200, {
                'build': BUILD,
                'detector': self.server.neural.status,
                'ocr': 'OCR-B' if CFG.ocrb_dir else 'Tesseract English',
                'fast': 'FastMRZ neural OCR' if self.server.fast else None,
            })
        if self.path not in assets: return self.respond(404,{'message':'Not found.'})
        filename,ctype=assets[self.path]; self.send(200,(ROOT/'static'/filename).read_bytes(),ctype)
    def do_POST(self):
        if not self.local() or self.headers.get('Origin') not in ('http://127.0.0.1:8765','http://localhost:8765',None): return self.respond(403,{'message':'Local requests only.'})
        if self.path not in ('/api/extract', '/api/extract/deep'):
            return self.respond(404, {'message': 'Not found.'})
        if self.headers.get_content_type() not in UPLOAD_TYPES:
            return self.respond(415, {'status': 'input_error', 'reason': 'unsupported_type',
                                      'message': 'Choose a PDF or supported image.'})
        try:
            size = int(self.headers.get('Content-Length', '-1'))
        except ValueError:
            size = -1
        if size < 0:
            return self.respond(400, {'status': 'input_error', 'reason': 'invalid_upload_length',
                                      'message': 'The upload size could not be determined. Choose the file again.'})
        if size == 0:
            return self.respond(400, {'status': 'input_error', 'reason': 'empty_upload',
                                      'message': 'The selected file is empty. Choose a nonempty PDF or image.'})
        if size > CFG.max_bytes:
            return self.respond(413, {'status': 'input_error', 'reason': 'upload_too_large',
                                      'message': 'The selected file exceeds 50 MB.'})
        if not self.server.extraction_lock.acquire(blocking=False):
            return self.respond(409, {
                'status': 'busy',
                'message': 'An extraction is already running. Try again when it finishes.',
            })
        try:
            try:
                data = self.rfile.read(size)
                if len(data) != size:
                    raise InputError('Incomplete upload.')
                quick = self.path == '/api/extract' and self.server.fast is not None
                config = replace(CFG, max_seconds=3) if quick else CFG
                result = extract(data, self.server.neural, config,
                                 fast=self.server.fast, quick=quick)
            except TimeoutError:
                self.respond(408, {'status': 'input_error', 'message': 'The upload timed out. Try again.'})
            except InputError as error:
                self.respond(400, {'status': 'input_error', 'message': str(error)})
            except ProcessingError as error:
                self.respond(422, {'status': 'processing_error', 'message': str(error)})
            except Exception:
                self.respond(500, {'status': 'processing_error',
                                   'message': 'Processing failed. Check the setup and try again.'})
            else:
                self.respond(200, result)
        finally:
            self.server.extraction_lock.release()


class ReaderServer(ThreadingHTTPServer):
    def __init__(self, address):
        self.extraction_lock = Lock()
        self.fast = None
        super().__init__(address, Handler)

if __name__=='__main__':
    server=ReaderServer(('127.0.0.1',8765))
    server.neural=NeuralDetector()
    if os.environ.get('MRZ_FAST', '1') == '1' and CFG.ocrb_dir:
        try:
            from fast_mrz import FastReader
            server.fast = FastReader()
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            print(f'FastMRZ unavailable ({type(error).__name__}). Using standard search.', flush=True)
        else:
            CFG = replace(CFG, max_seconds=45, max_ocr_crops=32)
            print('FastMRZ neural OCR with OCR-B confirmation enabled.', flush=True)
    print('MRZ Reader: http://127.0.0.1:8765',flush=True)
    print(server.neural.status,flush=True)
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close()
