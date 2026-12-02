import py_compile

py_compile.compile('app.py', doraise=True)

from app import app

client = app.test_client()
print('login_get', client.get('/login').status_code)
print('dashboard_unauth', client.get('/dashboard').status_code)
login = client.post('/api/login', json={'email': 'admin@pumpguard.local', 'password': 'admin123'})
print('api_login', login.status_code, login.get_json())
print('dashboard_auth', client.get('/dashboard').status_code)
