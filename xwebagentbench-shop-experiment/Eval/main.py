from WebShop_test import WebShop_test
import argparse
import os

parser = argparse.ArgumentParser()

# ours: only the `direct` method and two model callers are kept (upstream also has translate_en, self-translate_en, clp_en and more models).
# --model xwab-or     = any OpenRouter model (set OR_MODEL), --model xwab-vertex = Gemini on Vertex AI (set VX_MODEL)
parser.add_argument('--model', type=str, default='xwab-or')
parser.add_argument('--method', type=str, default='direct')
parser.add_argument('--language', type=str, default='en')
parser.add_argument('--root_log_path', type=str, default='./saved_log')
parser.add_argument('--test_n', type=int, default=200)

def check_dir(path):
    if not os.path.exists(path):
        try:
            os.makedirs(path)
        except OSError as e:
            print(f"An error occurred while creating path '{path}': {e.strerror}")

def main():
    args = parser.parse_args()
    saved_log_dir = f'{args.root_log_path}/{args.model}/{args.method}'
    check_dir(saved_log_dir)
    saved_log_path = f'{args.root_log_path}/{args.model}/{args.method}/{args.method}'

    print(f'start test, now test {args.language}')

    import xwab_gen
    if args.model == 'xwab-or':  # ours: OpenRouter caller
        test_model = WebShop_test(xwab_gen.openrouter_generator, saved_log_path)
    elif args.model == 'xwab-vertex':  # ours: Vertex AI (Gemini) caller
        test_model = WebShop_test(xwab_gen.vertex_generator, saved_log_path)
    else:
        raise SystemExit('error model name (use xwab-or or xwab-vertex).')

    if args.method == 'direct':
        total_score = test_model.test_direct(args.language, n=args.test_n)
    else:
        raise SystemExit('error method name (only direct is kept).')

    print('#'*40)
    print(f'model: {args.model}\nmethod: {args.method}\nlanguage: {args.language}\ntotal_score: {total_score*100}')
    print('#'*40)

if __name__ == '__main__':
    main()
