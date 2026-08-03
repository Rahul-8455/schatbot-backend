import sys, os
sys.path.append(r'C:/Users/HP/Desktop/Sipcon-bot/ChatBot-Awwa/backend')
from app.services.rag_services import rag_query
print('Running rag_query...')
iter_tokens, sources, buttons = rag_query('What is a Spring Genie?')
print('Sources count:', len(sources))
print('Buttons:', buttons)
# Consume iterator to show token count
count = sum(1 for _ in iter_tokens)
print('Token count:', count)
