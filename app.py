import os

from flask import Flask, render_template
from VirtualPainter import VirtualPainter

app = Flask(__name__)
app.register_blueprint(VirtualPainter, url_prefix="")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/contact")
def contact():
    return render_template("contact.html")

if __name__ == "__main__":
    debug = os.environ.get("FLASK_DEBUG") == "1"
    app.run(host="127.0.0.1", port=5000, debug=debug, use_reloader=debug)
