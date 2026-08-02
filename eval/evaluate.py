import csv
import os
import sys

base_dir = os.path.dirname(os.path.dirname(__file__))
sys.path.append(os.path.join(base_dir, 'code'))
import main

def evaluate():
    sample_messages = main.load_csv("sample_messages.csv")
    
    # Load all datasets required for context assembly
    profiles, message_history, history_index, business_accounts, user_business, images_db, voice_db = main.load_datasets()
    media_cache = {}
    
    total = 0
    action_correct = 0
    type_correct = 0
    perfect_match = 0
    mismatches = []
    
    input_keys = [
        "message_id", "user_id", "conversation_type", "sender_user_id", 
        "group_id", "business_id", "message_text", "media_type", 
        "media_id", "forwarded_count", "created_at"
    ]
    
    print(f"Generating predictions for {len(sample_messages)} sample messages...")
    
    for msg in sample_messages:
        # 1. Prepare clean input stripped of ground truth
        input_msg = {k: msg[k] for k in input_keys if k in msg}
        
        # 2. Run the core pipeline
        final_row, context = main.process_single_message(
            input_msg, profiles, message_history, history_index, business_accounts, 
            user_business, images_db, voice_db, media_cache
        )
        
        # 3. Compare with ground truth
        truth_action = msg.get('action', '').strip().lower()
        pred_action = final_row.get('action', '').strip().lower()
        
        truth_type = msg.get('message_type', '').strip().lower()
        pred_type = final_row.get('message_type', '').strip().lower()
        
        a_match = truth_action == pred_action
        t_match = truth_type == pred_type
        
        total += 1
        if a_match:
            action_correct += 1
        if t_match:
            type_correct += 1
        if a_match and t_match:
            perfect_match += 1
        else:
            mismatches.append({
                'message_id': msg["message_id"],
                'expected_action': truth_action,
                'predicted_action': pred_action,
                'expected_type': truth_type,
                'predicted_type': pred_type,
                'reason': final_row.get('reason', '')
            })
            
    print(f"--- Evaluation Results ({total} messages) ---")
    if total > 0:
        print(f"Action Accuracy: {action_correct / total * 100:.2f}% ({action_correct}/{total})")
        print(f"Type Accuracy:   {type_correct / total * 100:.2f}% ({type_correct}/{total})")
        print(f"Overall Perfect: {perfect_match / total * 100:.2f}% ({perfect_match}/{total})")
    
    print("\n--- Mismatches ---")
    for m in mismatches:
        print(f"[{m['message_id']}]")
        if m['expected_action'] != m['predicted_action']:
            print(f"  Action: Expected '{m['expected_action']}', got '{m['predicted_action']}'")
        if m['expected_type'] != m['predicted_type']:
            print(f"  Type:   Expected '{m['expected_type']}', got '{m['predicted_type']}'")
        print(f"  Reason: {m['reason']}")
        print()

if __name__ == "__main__":
    evaluate()
