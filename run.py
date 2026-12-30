import os
import threading
import time
import webbrowser

from http.server import ThreadingHTTPServer

from server import Handler


def main():
    host = os.environ.get("WAREHOUSE_HOST", "127.0.0.1")
    port = int(os.environ.get("WAREHOUSE_PORT", "8765"))
    try:
        httpd = ThreadingHTTPServer((host, port), Handler)
    except OSError as error:
        print("Could not start the local server on %s:%s: %s" % (host, port, error))
        input("Press Enter to close.")
        return
    url = "http://%s:%d" % (host, port)
    print("Smart Warehouse MAS is starting at %s" % url)
    timer = threading.Timer(0.7, lambda: webbrowser.open(url))
    timer.daemon = True
    timer.start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Smart Warehouse MAS.")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
