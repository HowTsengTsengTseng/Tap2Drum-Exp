import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tap2drum.common import ROOT, parser, project_path, write


def main():
    p = parser()
    p.add_argument('stage',choices=['inventory','plan','captions','codec','text','validate'])
    p.add_argument('--metadata',type=project_path)
    p.add_argument('--kits',type=project_path,default=ROOT/'configs/egmd_kits.csv')
    p.add_argument('--smoke',action='store_true',help='plan a small separate subset')
    p.add_argument('--train-rounds',type=int,help='explicit reduced plan, targets per performance')
    p.add_argument('--device',default='cuda')
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--dac-checkpoint',type=project_path)
    p.add_argument('--revision',help='full HF model + processor commit SHA')
    from tap2drum.captions import STAGES
    p.add_argument('--through',choices=STAGES,default='candidates',help='last caption substage')
    p.add_argument('--review-only',action='store_true',help='import review without any model calls')
    p.add_argument('--auto-select',action='store_true',help='select timbre descriptions automatically without human approval')
    p.add_argument('--dtype',choices=['float16','float32'])
    args = p.parse_args()
    if args.auto_select and (args.stage!='captions' or args.review_only or args.through!='candidates'):
        p.error('--auto-select requires the full captions stage')
    if args.train_rounds is not None and (args.stage!='plan' or not 1<=args.train_rounds<=16):
        p.error('--train-rounds applies only to plan and must be 1..16')
    if args.batch_size<1:
        p.error('batch size must be positive')
    if args.smoke and args.stage!='plan':
        p.error('--smoke is only needed when planning')
    try:
        if args.stage in ('inventory','plan'):
            from tap2drum.plan import inventory,plan
            (inventory if args.stage=='inventory' else plan)(args)
        elif args.stage=='validate':
            from tap2drum.validate import validate
            validate(args)
        else:
            from tap2drum.models import gpu
            gpu(args)
    except Exception as exc:
        import os
        token = os.getenv('HF_TOKEN')
        detail = str(exc).replace(token,'[redacted]') if token else str(exc)
        write(args.output_root/f'reports/{args.stage}-failure.json',
              dict(error=type(exc).__name__,detail=detail))
        if token and token in str(exc):
            raise RuntimeError(detail) from None
        raise


if __name__=='__main__':
    main()
