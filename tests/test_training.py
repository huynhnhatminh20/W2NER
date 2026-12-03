import torch
from src.training.checkpoint import save_checkpoint, load_checkpoint, seed_everything, rng_state, restore_rng


def test_optimizer_scheduler_resume_equivalence(tmp_path):
    seed_everything(17)
    model = torch.nn.Linear(3, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=.9)

    def update(m, opt, sched):
        opt.zero_grad()
        m(torch.randn(2, 3)).square().mean().backward()
        opt.step()
        sched.step()

    update(model, optimizer, scheduler)
    path = tmp_path / 'resume.pt'
    save_checkpoint(path, {'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                           'scheduler': scheduler.state_dict(), 'rng': rng_state()})
    update(model, optimizer, scheduler)
    expected = {key: value.clone() for key, value in model.state_dict().items()}
    restored = torch.nn.Linear(3, 2)
    opt = torch.optim.AdamW(restored.parameters(), lr=.01)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=.9)
    state = load_checkpoint(path)
    restored.load_state_dict(state['model'])
    opt.load_state_dict(state['optimizer'])
    sched.load_state_dict(state['scheduler'])
    restore_rng(state['rng'])
    update(restored, opt, sched)
    for key in expected:
        torch.testing.assert_close(expected[key], restored.state_dict()[key], rtol=0, atol=0)
    assert opt.param_groups[0]['lr'] == optimizer.param_groups[0]['lr']
