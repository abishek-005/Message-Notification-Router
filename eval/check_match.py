import csv

def load_csv(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        return list(reader)

messages = load_csv('dataset/messages.csv')
samples = load_csv('dataset/sample_messages.csv')

for s in samples:
    found = False
    for m in messages:
        if s['message_text'].strip() == m['message_text'].strip() and s['message_text'].strip() != "":
            print(f"Match: {s['message_id']} -> {m['message_id']}")
            found = True
            break
    if not found and s['media_id']:
        for m in messages:
            if s['media_id'] == m['media_id']:
                print(f"Match by media: {s['message_id']} -> {m['message_id']}")
                found = True
                break
    if not found:
        print(f"No match for: {s['message_id']}")
