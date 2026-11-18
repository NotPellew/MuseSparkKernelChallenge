"""Exercise the sealed request client against a real local SSE socket in the judge image."""
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import sys
import threading

import arm


class Stub(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert self.path == "/generate" and len(body["input_ids"]) == arm.N and body["sampling_params"]["max_new_tokens"] == 1
        with (arm.OUT/"server.log").open("a") as log:
            for n in arm.CHUNKS:
                log.write(f"Prefill batch, #new-token: {n}, cuda graph: True\n")
        self.send_response(200)
        self.end_headers()
        for count in (0,1):
            meta = dict(completion_tokens=count,prompt_tokens=arm.N,cached_tokens=self.server.cached)
            self.wfile.write(("data: "+json.dumps({"meta_info":meta})+"\n\n").encode())
        self.wfile.write(b"data: [DONE]\n\n")


if __name__ == "__main__":
    arm.PROMPTS = Path(sys.argv[1])
    (arm.OUT/"server.log").touch()
    for cached in (0,32):
        with HTTPServer(("127.0.0.1",0),Stub) as http:
            http.cached=cached
            arm.URL=f"http://127.0.0.1:{http.server_port}"
            thread=threading.Thread(target=http.handle_request)
            thread.start()
            try:
                if cached:
                    try:arm.request(6201,"E")
                    except ValueError as exc: assert exc.args[0][0]=="request"
                    else:raise AssertionError("accepted cached request")
                else:
                    record=arm.request(6201,"E")
                    assert record["completion"]==1 and len(record["chunks"])==5
            finally:thread.join()
    print("HTTP_SSE_OK real sealed 74160 IDs, one token, five chunks; cached request rejected")

