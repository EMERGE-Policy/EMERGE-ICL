"""Export a saved control cycle or a selected model input without running a policy."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from emerge_icl.context.archive import load_model_input, load_model_output, shared_observations
from emerge_icl.records.export import cycle_overview, saved_episode
from emerge_icl.records.store import read_cycles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--workspace', type=Path)
    source.add_argument('--input', type=Path, help='control_context/cycles/<observation>/agent_calls/<run>/<iteration>.json')
    parser.add_argument('--step', type=int, help='Observation step at the start of a cycle')
    parser.add_argument('--raw', action='store_true', help='Include complete saved model calls and raw operation views')
    parser.add_argument('--legacy', action='store_true', help='Export the expanded compatibility cycle view')
    parser.add_argument('--section', choices=['fixed','reference','initial_scene','history',
                        'execution_evidence','current'], help='Select a saved model-input section')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.input:
        result = load_model_input(args.input, inline_images=False)
        result['output']=load_model_output(args.input)
        if args.section:
            observations = shared_observations(result['messages'])
            manifest = json.loads(args.input.read_text())
            sections = manifest.get('input',manifest)['selection']['message_sections']
            indices = [i for section in sections if section['name'] == args.section
                       for i in range(section['start'],section['end'])]
            result['messages'] = [result['messages'][i] for i in indices]
            result['section'] = args.section
            result['original_message_indices'] = indices
            # The saved input defines shared observations once, sometimes in history.
            result['shared_observations'] = observations
    else:
        if args.legacy:
            result = read_cycles(args.workspace / 'artifacts')
            if args.step is not None:
                result = [c for c in result if (c.get('observation') or {}).get('step') == args.step]
        else:
            result=(saved_episode if args.raw else cycle_overview)(args.workspace,step=args.step)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(args.output)


if __name__ == '__main__':
    main()
