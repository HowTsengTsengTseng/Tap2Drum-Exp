import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tap2drum.common import ROOT, parser, write


def main():
    p = parser()
    p.add_argument('stage',choices=['inventory','plan','captions','codec','text','validate'])
    p.add_argument('--metadata',type=Path)
    p.add_argument('--kits',type=Path,default=ROOT/'configs/egmd_kits.csv')
    p.add_argument('--smoke',action='store_true',help='plan a small separate subset')
    p.add_argument('--train-rounds',type=int,help='explicit reduced plan, targets per performance')
    p.add_argument('--device',default='cuda')
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--revision',help='full HF model + processor commit SHA')
    args = p.parse_args()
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
        write(args.output_root/f'reports/{args.stage}-failure.json',
              dict(error=type(exc).__name__,detail=str(exc)))
        raise


if __name__=='__main__':
    main()
