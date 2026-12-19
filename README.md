git clone https://github.com/leamentmiles-maker/letterclear.git

pkill -f llama-server

ollama serve
# in another terminal:
ollama pull llama3.1

curl http://localhost:11434/v1/models


open your program folder in terminal by going to it's directory 

cd ~/Desktop/letterclear

you can skip kill commands if your port isn't running anything I'd just do it incase you run an other program in the future that uses that port or when finished with program 

# Find process on port 5000
lsof -i :5000
# or
ss -tulpn | grep 5000
# or
fuser 5000/tcp

# Kill it
kill -9 $(lsof -t -i:5000)
# or
fuser -k 5000/tcp
# or kill by name
pkill -f "gunicorn"
pkill -f "python app.py"




pip install gunicorn
gunicorn -w 2 -b 127.0.0.1:5000 --timeout 180 app:app
