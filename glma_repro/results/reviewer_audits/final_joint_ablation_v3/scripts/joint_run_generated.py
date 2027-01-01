def run(args):
    torch.set_num_threads(1)
    if torch.__version__.split('+')[0]!='2.5.1':raise RuntimeError('Torch 2.5.1 required')
    torch.manual_seed(args.seed);np.random.seed(args.seed);outdir=Path(args.output);outdir.mkdir(parents=True,exist_ok=True)
    if (outdir/'checkpoint.pt').exists() and not args.resume:raise FileExistsError('Run exists; use --resume or a new directory')
    cache=FrozenCache();manifest=json.loads((ROOT/'assets'/'eval_manifest.json').read_text())
    policy=build_policy(cache,args.policy_kind,args.latent_dim,args.encoder_type).cpu()
    if args.common_control and args.policy_kind!='GLMA-Full':
        common=torch.load(args.common_control,map_location='cpu',weights_only=False)
        for name in ('adapter','margin','actuator'):getattr(policy,name).load_state_dict(common[name])
    fast=list(policy.goal_actor.parameters()) if hasattr(policy,'goal_actor') else []
    semantic=list(policy.semantic_head.parameters()) if hasattr(policy,'semantic_head') else []
    fast=[p for p in fast if p.requires_grad];semantic=[p for p in semantic if p.requires_grad]
    critic=list(policy.critic.parameters())+(list(policy.episode_critic.parameters()) if hasattr(policy,'episode_critic') else []);ids={id(p) for p in fast+semantic+critic}
    optimizer=torch.optim.Adam([{'params':[p for p in policy.parameters() if p.requires_grad and id(p) not in ids],'lr':3e-4},
                               {'params':fast,'lr':9e-4},{'params':[p for p in semantic if p.ndim>1],'lr':args.semantic_lr,'weight_decay':1e-5},{'params':[p for p in semantic if p.ndim==1],'lr':args.semantic_lr},{'params':critic,'lr':9e-4,'constant_lr':True}])
    semantic_optimizer=torch.optim.Adam(semantic,lr=args.semantic_lr) if semantic else None
    for group in optimizer.param_groups:group['initial_lr']=group['lr']
    topo_enabled=args.policy_kind=='GLMA-Full' and not args.no_ltopo
    config={**{k:v for k,v in vars(args).items() if k!='progress_callback'},'stage1_protocol':'joint_onephase_v3','shield_interface':'paired_onpolicy_v31b_anchor_span','device':'cpu','hardware':{'platform':platform.platform(),'machine':platform.machine(),'cpu_count':os.cpu_count()},
        'versions':{k:importlib.metadata.version(k) for k in ('torch','numpy','scipy','osqp','gymnasium','transformers','pillow')},
        'lr':3e-4,'gamma_per_decision':getattr(args,'gamma',.99),'gae_lambda':getattr(args,'gae_lambda',.95),'ppo_clip':.2,'physics_dt':.02,'offline':True,
        'adapter':{'dims':[cache.input_dim,32,args.latent_dim],'spectral_caps':[.9,.9],'certificate':policy.adapter.certificate()},
        'architecture':str(policy),'frozen_cache_sha256':cache.manifest['cache_sha256'],'parameter_count':sum(p.numel() for p in policy.parameters()),
        'protocol_notes':['Native 6-DOF RK4, not recovered manuscript results.','Shared learned actors command velocity directly; no goal autopilot.',
          'Navigation PPO excludes style; semantic PPO uses arrival-gated episodic style only.',
          'Joint one-phase training: navigation/topology PPO after each identical-context antithetic pair; semantic PPO after six pairs, active from episode1. No maturity selection, rollback or permanent trunk freezing. Original detached head objective, schedules and training-anchor projection retained.',
          'Actor observations may repeat; HO-CBF and physics still run every 0.02 s.','Adapter/margin fixed within each two-episode antithetic pair; navigation PPO updates between pairs. Margin/actuator are the original fixed control-design modules.',
          'AAS never enters reward; training-text anchor weights modulate actual distance, proximity and jerk costs.',
          'Optional start curriculum is training-only; canonical test starts, goals and success thresholds unchanged.',
          'Data fraction is on-policy rollout budget fraction, not a claim of offline-label efficiency.']}
    if not (outdir/'train_config.json').exists():atomic_json(outdir/'train_config.json',config)
    if args.aas_calibration:
        W=load_aas(args.aas_calibration)
    elif args.resume and (outdir/'aas_calibration.npz').exists():
        W=load_aas(outdir/'aas_calibration.npz')
    else:W=calibrate_aas(cache,policy,args,outdir)
    probe_context,probe_reference=cache.topology_batch('hospital_wards_0',args.modality,args.no_llm,args.data_fraction)
    def probe():
        with torch.no_grad():return float(topology_loss(policy.adapter(probe_context),probe_reference,args.beta)) if args.policy_kind=='GLMA-Full' else None
    initial=probe();history=[];topo_values=[initial];steps=0;first_episode=0;prior_wall=0.;initial_eval=None;semantic_buffer=[];semantic_replay=[];pending_pair=None;epsilon_queue=[];pending_navigation=None;training_stage=1;stage2_started_episode=None;stage1_best=None;stage1_window=[]
    checkpoint=outdir/'last.pt'
    if args.resume and checkpoint.exists():
        saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
        if saved['config'].get('shield_interface')!='paired_onpolicy_v31b_anchor_span':raise ValueError('Incompatible motor-space checkpoint; use a clean run directory')
        if saved['config'].get('stage1_protocol')!='joint_onephase_v3':raise ValueError('Stage1 protocol changed; use a fresh run directory')
        if saved['cache_sha256']!=cache.manifest['cache_sha256']:raise ValueError('Resume cache changed')
        policy.load_state_dict(saved['policy']);optimizer.load_state_dict(saved['optimizer']);
        if semantic_optimizer is not None:semantic_optimizer.load_state_dict(saved['semantic_optimizer'])
        torch.set_rng_state(saved['torch_rng']);np.random.set_state(saved['numpy_rng'])
        history=saved['history'];topo_values=saved['topo_values'];initial=saved['initial'];steps=saved['steps'];first_episode=saved['next_episode'];prior_wall=saved['training_wall'];initial_eval=saved['initial_eval'];semantic_buffer=saved.get('semantic_buffer',[]);semantic_replay=saved.get('semantic_replay',[]);pending_pair=saved.get('pending_pair');epsilon_queue=saved.get('epsilon_queue',[]);pending_navigation=saved.get('pending_navigation');training_stage=saved.get('training_stage',1);stage2_started_episode=saved.get('stage2_started_episode');stage1_best=saved.get('stage1_best');stage1_window=saved.get('stage1_window',[])
    configure_joint(policy,training_stage==2)
    start=perf_counter();deadline=start+args.wall_seconds if args.wall_seconds>0 else float('inf')
    if args.evaluate_initial and initial_eval is None:initial_eval=evaluate(cache,policy,args,W,manifest)
    layouts=[f'{d}_{i}' for i in range(4) for d in DOMAINS]
    train_ids=cache.train_ids
    budget=max(1,int(np.ceil(args.episodes*args.data_fraction)))
    def save(next_episode):
        state={'policy':policy.state_dict(),'optimizer':optimizer.state_dict(),'config':config,'aas_map':W,'history':history,'topo_values':topo_values,'initial':initial,'steps':steps,
            'semantic_optimizer':semantic_optimizer.state_dict() if semantic_optimizer else None,'training_stage':training_stage,'stage2_started_episode':stage2_started_episode,'stage1_best':stage1_best,'stage1_window':stage1_window,'semantic_buffer':semantic_buffer,'semantic_replay':semantic_replay,'pending_pair':pending_pair,'epsilon_queue':epsilon_queue,'pending_navigation':pending_navigation,'next_episode':next_episode,'training_wall':prior_wall+perf_counter()-start,'initial_eval':initial_eval,'cache_sha256':cache.manifest['cache_sha256'],
            'torch_rng':torch.get_rng_state(),'numpy_rng':np.random.get_state()}
        tmp=checkpoint.with_suffix('.tmp');torch.save(state,tmp);tmp.replace(checkpoint)
        atomic_json(outdir/'progress.json',{'episodes_completed':next_episode,'target_episodes':budget,'steps':steps,'last_episode':history[-1] if history else None,'elapsed_seconds':state['training_wall']})
    for episode in range(first_episode,budget):
        # Reserve time for final development evaluation and disk writes.
        if perf_counter()>deadline-12:break
        scene=layouts[episode%len(layouts)];prompt_id=int(train_ids[(episode//len(layouts)+episode)%len(train_ids)])
        semantic_active=True;semantic_age=episode
        training_stage=1;stage2_started_episode=None # ONE phase, not a frozen Stage2.
        configure_joint(policy,semantic_active)
        nav_lr_scale=navigation_lr_multiplier(episode,budget,semantic_age,semantic_active)
        nav_tail_scale=navigation_tail_multiplier(semantic_age,semantic_active)
        stage1_damping=stage1_lr_multiplier(episode,history[-10:])
        for group in optimizer.param_groups:group['lr']=group['initial_lr']*nav_lr_scale*(stage1_damping if any(group is g for g in optimizer.param_groups[:2]) else 1.)
        if hasattr(policy,'exploration_scale'):
            target=max(.20,1.-.80*episode/80.)
            if history and np.mean([e['SR'] for e in history[-10:]])>=.6:target=min(target,.22)
            policy.exploration_scale.mul_(.9).add_(.1*target)
        curriculum=curriculum_scale(episode,args.train_curriculum)
        semantic_sigma=semantic_exploration_sigma(semantic_age) if semantic_active else .35
        effective_semantic_kl=semantic_kl_limit(semantic_age,args.semantic_target_kl) if semantic_active else None
        epsilon=None;paired=None;seed=1000+args.seed+episode;reverse=bool(episode%2)
        if semantic_active:
            if pending_pair is None:
                # Training-anchor scheduling only: two pairs per anchor in
                # each six-pair batch. IDs never enter the sampler or update.
                prompt_id=int(train_ids[:3][(semantic_age//2)%3])
                if not epsilon_queue:epsilon_queue=list(orthogonal_gaussian_directions().unbind(0))
                epsilon=epsilon_queue.pop(0)
                pending_pair={'epsilon':epsilon,'scene':scene,'prompt':prompt_id,'seed':seed,'reverse':reverse,'sigma':semantic_sigma,'curriculum':curriculum,'exploration_scale':policy.exploration_scale.clone(),'collection_age':semantic_age}
            else:
                paired=pending_pair;pending_pair=None
                scene=paired['scene'];prompt_id=paired['prompt'];seed=paired['seed'];reverse=paired['reverse'];semantic_sigma=paired['sigma'];curriculum=paired['curriculum'];epsilon=-paired['epsilon'];policy.exploration_scale.copy_(paired['exploration_scale'])
        env=make_env(cache,policy,args,scene,prompt_id,W,curriculum=curriculum);obs,_=env.reset(seed=seed,options={'reverse_route':reverse})
        semantic_context=tensors(obs)['context']
        # Keep semantic LR active through the useful post-navigation window.
        semantic_ids={id(p) for p in policy.semantic_head.parameters()} if hasattr(policy,'semantic_head') else set()
        for group in optimizer.param_groups:
            if any(id(p) in semantic_ids for p in group['params']):group['lr']=0. if semantic_active else group['initial_lr'] # Head uses its own episodic Adam optimizer.
        semantic_record=(policy.begin_semantic_episode(semantic_context,semantic_sigma,epsilon) if semantic_active else policy.begin_semantic_episode(semantic_context,semantic_sigma,epsilon=torch.zeros(3))) if hasattr(policy,'begin_semantic_episode') else None
        collection_record=semantic_ppo_record(policy,semantic_context,semantic_record[0],semantic_record[1],semantic_sigma,0.)
        if semantic_active:
            if paired is None:pending_pair['action_rng']=torch.get_rng_state()
            else:torch.set_rng_state(paired['action_rng'])
        rollout_snapshot=None if semantic_active else {'policy':copy.deepcopy(policy.state_dict()),'optimizer':copy.deepcopy(optimizer.state_dict())}
        observations=[];actions=[];log_probs=[];values=[];rewards=[];terminals=[]
        with measure_navigation_authority(policy,True) as det_samples:
            while not env.finished:
                current=tensors(obs)
                with torch.no_grad():action,logp,value=policy.act_agents(current) if args.policy_kind=='GLMA-Full' else policy.act(current)
                reward_sum=np.zeros(5) if args.policy_kind=='GLMA-Full' else 0.;term=False
                for repeat in range(args.action_repeat):
                    obs,reward,term,trunc,info=env.step(action.numpy(),observe=(not getattr(args,'decision_observations',False) or repeat==args.action_repeat-1));steps+=1;reward_sum+=(np.asarray(info['agent_navigation_rewards']) if args.policy_kind=='GLMA-Full' else reward-info.get('agent_style_rewards',np.zeros(5)).mean())*(getattr(args,'gamma',.99)**(repeat/args.action_repeat))
                    if term or trunc:break
                observations.append(current);actions.append(action);log_probs.append(logp);values.append(value.numpy());rewards.append(.1*reward_sum);terminals.append(term)
        with torch.no_grad():_,bootstrap=policy.distribution_value(tensors(obs),per_agent=True) if args.policy_kind=='GLMA-Full' else policy.distribution_value(tensors(obs))
        # The benchmark has a finite deadline: timeout is failure, not an
        # unobserved continuation worth the critic's current prediction.
        finite=getattr(args,'finite_episode',False)
        bootstrap_value=np.zeros_like(bootstrap.numpy()) if finite else bootstrap.numpy()
        advantages,returns=gae(rewards,values,bootstrap_value,terminals,gamma=getattr(args,'gamma',.99),lam=getattr(args,'gae_lambda',.95));advantages=torch.tensor(advantages)
        advantages=(advantages-advantages.mean(dim=0))/(advantages.std(dim=0,unbiased=False)+1e-8)
        returns=torch.tensor(returns);old_logp=torch.stack(log_probs);action_tensor=torch.stack(actions)
        batch={k:torch.stack([o[k] for o in observations]) for k in observations[0]}
        if args.policy_kind=='GLMA-Full':
            batch=flatten_agent_batch(batch);action_tensor=action_tensor.reshape(-1,1,action_tensor.shape[-1])
        advantages=advantages.flatten();returns=returns.flatten();old_logp=old_logp.flatten()
        old_value_vector=torch.as_tensor(np.asarray(values),dtype=torch.float32).flatten()
        # Preserve the original identical-context antithetic invariant. Navigation
        # PPO runs after BOTH rollouts, using both collected per-agent batches.
        defer_navigation=pending_pair is not None
        current_navigation={'batch':batch,'action_tensor':action_tensor,'advantages':advantages,'returns':returns,'old_logp':old_logp}
        if defer_navigation:
            assert pending_navigation is None
            pending_navigation=current_navigation
        else:
            assert pending_navigation is not None
            previous=pending_navigation
            batch={k:torch.cat([previous['batch'][k],batch[k]],dim=0) for k in batch}
            action_tensor=torch.cat([previous['action_tensor'],action_tensor],dim=0)
            advantages=torch.cat([previous['advantages'],advantages],dim=0)
            returns=torch.cat([previous['returns'],returns],dim=0)
            old_logp=torch.cat([previous['old_logp'],old_logp],dim=0)
            pending_navigation=None
            TRACE['nav_update_pairs']+=1
        ctx,ref=cache.topology_batch(scene,args.modality,args.no_llm,args.data_fraction);loss_values=[];kl_values=[];clip_values=[];value_losses=[]
        stop_update=False
        for epoch in range(0 if defer_navigation else args.epochs):
            for indices in torch.randperm(advantages.numel()).split(args.batch_size):
                sub={k:v[indices] for k,v in batch.items()};new_logp,entropy,value=policy.evaluate_agents(sub,action_tensor[indices]) if args.policy_kind=='GLMA-Full' else policy.evaluate(sub,action_tensor[indices])
                new_logp=new_logp.flatten();entropy=entropy.flatten();value=value.flatten()
                ratio=torch.exp((new_logp-old_logp[indices]).clamp(-20,20));surrogate=torch.minimum(ratio*advantages[indices],ratio.clamp(.8,1.2)*advantages[indices])
                delta=(new_logp-old_logp[indices]).detach();kl_values.append(float(((ratio.detach()-1)-delta).mean()));clip_values.append(float(((ratio.detach()-1).abs()>.2).float().mean()))
                if getattr(args,'target_kl',0)>0 and kl_values[-1]>args.target_kl:
                    stop_update=True;break
                value_loss=torch.nn.functional.smooth_l1_loss(value,returns[indices]);value_losses.append(float(value_loss.detach()))
                ppo=-surrogate.mean()+.5*value_loss-.01*entropy.mean()
                topo=topology_loss(policy.adapter(ctx),ref,args.beta) if topo_enabled else ppo.new_zeros(())
                # Navigation PPO never optimizes style credit or head priors.
                loss=ppo+args.topo_weight*topo
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite PPO loss')
                optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(policy.parameters(),.5);optimizer.step();project_current_head(policy);loss_values.append(float(loss.detach()))
            if stop_update:break
        episode_stats=env.episode_metrics()
        semantic_return=completion_style_return(env.reward_components,episode_stats['per_agent_arrival_rate'],env.collision,episode_stats['mean_speed'],env.reward_weights)
        semantic_update_epochs=0;semantic_update_kl=None;semantic_update_clip=None;semantic_logit_delta=None;semantic_step_scales=[];awr_diagnostics=None
        if semantic_record is not None:
            sample,old_lp,old_v=semantic_record
            if semantic_active:
                collection_record['return']=float(semantic_return)
                semantic_buffer.append(collection_record)
                if pending_pair is None and len(semantic_buffer)==12:
                    stats=head_update(policy.semantic_head,semantic_optimizer,semantic_buffer,semantic_age,args.semantic_lr,args.semantic_epochs,args.semantic_target_kl,args.pair_adv_scale)
                    semantic_update_epochs=stats['epochs'];semantic_update_kl=stats['kl'];semantic_step_scales=stats['step_scales'];semantic_logit_delta=stats['logit_delta'];semantic_update_clip=stats['clip_fraction']
                    semantic_buffer.clear()
            else:
                for _ in range(args.epochs):
                    _,ep_value=policy.episode_distribution(semantic_context,semantic_sigma)
                    baseline_loss=.5*torch.nn.functional.mse_loss(ep_value/30.,torch.tensor(semantic_return/30.))
                    optimizer.zero_grad();baseline_loss.backward();torch.nn.utils.clip_grad_norm_(policy.parameters(),.5);optimizer.step()
            policy.end_semantic_episode()
        value=probe();topo_values.append(value);ep=env.episode_metrics();ep.update(awr_diagnostics=awr_diagnostics,semantic_replay_size=len(semantic_replay),training_stage=training_stage,stage2_started_episode=stage2_started_episode,effective_semantic_kl=effective_semantic_kl,navigation_lr_multiplier=nav_lr_scale,navigation_tail_multiplier=nav_tail_scale,semantic_update_epochs=semantic_update_epochs,semantic_step_scales=semantic_step_scales,semantic_update_kl=semantic_update_kl,semantic_update_clip_fraction=semantic_update_clip,semantic_logit_delta_mean=semantic_logit_delta,semantic_lr=args.semantic_lr*semantic_lr_multiplier(semantic_age) if semantic_active else args.semantic_lr,pair_adv_scale=args.pair_adv_scale,semantic_head_row_gradient_norms=policy.semantic_head.weight.grad.norm(dim=1).tolist() if hasattr(policy,'semantic_head') and policy.semantic_head.weight.grad is not None else None,semantic_head_gradient_norm=float(policy.semantic_head.weight.grad.norm()) if hasattr(policy,'semantic_head') and policy.semantic_head.weight.grad is not None else None,episode=episode,semantic_active=semantic_active,semantic_age=semantic_age,semantic_episode_return=semantic_return,semantic_sigma=semantic_sigma,exploration_scale=float(policy.exploration_scale) if hasattr(policy,'exploration_scale') else None,value_target_mean=float(returns.mean()),value_target_std=float(returns.std(unbiased=False)),value_explained_variance=float(1-(current_navigation['returns']-old_value_vector).var(unbiased=False)/(current_navigation['returns'].var(unbiased=False)+1e-8)),value_loss=float(np.mean(value_losses)) if value_losses else 0.,learning_rates=[g['lr'] for g in optimizer.param_groups],approx_kl=float(np.mean(kl_values)) if kl_values else 0.,clip_frac=float(np.mean(clip_values)) if clip_values else 0.,log_std=policy.log_std.detach().tolist(),topology_probe=value,optimization_loss=float(np.mean(loss_values)) if loss_values else 0.,curriculum=curriculum)
        ep['ep_det_mag']=float(np.mean(det_samples)) if det_samples else 0.
        ep['stage1_lr_damping']=stage1_damping
        ep['joint_one_phase']=True;ep['joint_navigation_update']=not defer_navigation;ep['joint_projection_calls']=TRACE['projection_calls']
        ep['stage1_restored']=False
        if not semantic_active and rollout_snapshot is not None and len(stage1_window)>=9:
            window=stage1_window[-9:]+[ep]
            action,score=stage1_rolling_decision(window,None if stage1_best is None else stage1_best['score'])
            if action=='save':
                stage1_best={**rollout_snapshot,'score':score,'episode':episode,'ep_SR':ep['SR'],'ep_det_mag':ep['ep_det_mag']}
            elif action=='restore':
                policy.load_state_dict(stage1_best['policy']);optimizer.load_state_dict(stage1_best['optimizer']);ep['stage1_restored']=True
        if not semantic_active:stage1_window=stage1_readiness_append(stage1_window,ep,ep['stage1_restored'])
        history.append(ep)
        callback=getattr(args,'progress_callback',None)
        if callback and (episode+1)%getattr(args,'log_every',10)==0:
            callback({'kind':'train','episode':episode+1,'target':budget,'elapsed':prior_wall+perf_counter()-start,'history':history[-10:]})
        if (episode+1)%args.checkpoint_every==0:save(episode+1)
        if getattr(args,'dev_snapshot_every',0) and (episode+1)%args.dev_snapshot_every==0:
            snapshot=evaluate(cache,policy,args,W,manifest)
            atomic_json(outdir/f'dev{episode+1:03d}.json',snapshot)
            if callback:callback({'kind':'dev','episode':episode+1,'metrics':snapshot['metrics'],'episodes':snapshot['episodes']})
            torch.save({'policy':policy.state_dict(),'config':config,'aas_map':W,'episode':episode+1},outdir/f'episode{episode+1:03d}.pt')
        if (episode+1)%20==0:torch.save({'policy':policy.state_dict(),'config':config,'aas_map':W,'episode':episode+1},outdir/f'episode{episode+1:03d}.pt')
        if episode+1==args.matched_episodes:torch.save({'policy':policy.state_dict(),'config':config,'aas_map':W},outdir/'matched.pt')
    wall=prior_wall+perf_counter()-start;save(len(history))
    final_eval=evaluate(cache,policy,args,W,manifest);final=probe()
    if any(not torch.isfinite(p).all() for p in policy.parameters()):raise FloatingPointError('Nonfinite parameters')
    tmp=outdir/'checkpoint.tmp';torch.save({'policy':policy.state_dict(),'optimizer':optimizer.state_dict(),'config':config,'aas_map':W},tmp);tmp.replace(outdir/'checkpoint.pt')
    throughput=steps/max(wall,1e-9);eval_rate=final_eval['steps']/max(final_eval['wall_seconds'],1e-9)
    passed=None
    if initial_eval:
        a=initial_eval['metrics'];b=final_eval['metrics']
        passed=bool(b['SR']>0 and b['AAS'] is not None and a['AAS'] is not None and b['AAS']>a['AAS'])
    result={'scope':'New offline native-RK4 experiments, not manuscript results.','initial_topology_loss':initial,'final_topology_loss':final,'topology_probe_history':topo_values,
        'episodes_trained':len(history),'target_episodes':budget,'training_complete':len(history)>=budget,'training_steps':steps,'training_wall_seconds':wall,
        'cpu_training_steps_per_second':throughput,'cpu_eval_steps_per_second':eval_rate,'evaluation_steps':final_eval['steps'],
        'evaluation_metrics':final_eval['metrics'],'evaluation_shield_failures':final_eval['shield_failures'],'training_episodes':history,'evaluation_episodes':final_eval['episodes'],
        'initial_evaluation':initial_eval,'convergence_gate_passed':passed,'evaluation_split':'development (31000+) with training prompts' if args.development_eval else 'paired final test seeds (42000+)',
        'benchmark_estimate':{'assumption':'5000 training episodes plus 50 evaluation episodes, each max_steps physics steps, PER configuration.','per_configuration_hours':(5000*args.max_steps/throughput+50*args.max_steps/max(eval_rate,1e-9))/3600 if throughput>0 else None}}
    atomic_json(outdir/'metrics.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('training_episodes','evaluation_episodes','topology_probe_history','initial_evaluation')},indent=2));return result
