"""Differential and transaction checks. The separate large stress case is opt-in."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import os
from threading import Barrier
import unittest

from experiments.hera.h2_8.fixture import ROOT, fixture, make_inventory, probes, template, workload
from hera.candidates import GeneratedCandidate
from hera.catalog import CandidateCatalog, PlanFingerprint
from hera.index import NodeResourceIndex
from hera.ledger import AdmissionRejected, GenerationConflict, NodeResourceLedger
from hera.ledger.indexed import IndexedResourceLedger, ResourceStateSummary
from hera.models import Job, ResourceEvidence, Unit
from hera.placement import JointPlacementOptimizer
from hera.resources import ResourceKey, ResourceKind
from hera.scheduler import ForecastDemand, FragmentationEstimator
from hera.scheduler.incremental_fragmentation import DemandIndex
from hera.scheduler.indexed_queue import IndexedJobQueue
from hera.scheduler.scalable import ScalableScheduler, Submission, replay
from hera.search import AnytimeSearch, CandidateCache, FeasibilityCache
from hera.search.budget import SearchBudgetManager, SearchConfig
from hera.search.placement import PlacementAudit, placements


class ScalableSearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config=SearchConfig.read(ROOT/"search_config.json")
        cls.exact=replace(cls.config,per_job_search_budget_ms=None,scheduling_round_budget_ms=None,
                          max_nodes_per_candidate=None,max_candidates_per_job=None,max_placements_per_plan=None,
                          max_branches_per_plan=None,max_candidate_evaluations_per_round=None,
                          max_fragmentation_alternatives_per_round=None,exact_gpu_sets=True,max_jobs_per_round=None)
        cls.inventory=make_inventory(6,4,"roomy")
        cls.w=workload(0)
        cls.a=template(cls.w,"sim-A",1,1000,8,.16)
        cls.b=template(cls.w,"sim-A",1,2000,8,.13)

    def job(self,identifier,work=None):
        return Job(identifier,work or self.w,10,self.a.plan.source)

    def setup_state(self,templ=None,inventory=None):
        ledger=IndexedResourceLedger(inventory or self.inventory)
        plans=templ or (self.a,self.b)
        with ledger.read() as state:
            index=NodeResourceIndex(state,plans)
        return ledger,state,index

    def instance(self,template,job,index,*,position=0,config=None):
        counters=PlacementAudit()
        generator=placements(template,index,SearchBudgetManager(config or self.exact).start_job(),counters)
        selection=tuple(p for p in generator)
        return template.bind(job,selection[position].bind(template,index.state),index.state)

    def test_pareto_removes_only_strictly_dominated_plan(self):
        slow=template(self.w,"sim-A",1,2500,24,.20)
        frontier=CandidateCatalog((self.a,self.b,slow)).for_job(self.job("w"))
        self.assertEqual(set(frontier),{self.a,self.b})

    def test_unknown_demands_do_not_participate_as_zero(self):
        unbound=ResourceEvidence.unknown(Unit.MILLICORES,self.a.plan.source,"not profiled")
        candidate=replace(self.a,ranks=(replace(self.a.ranks[0],cpu=unbound),))
        cat=CandidateCatalog((self.a,candidate))
        self.assertEqual(2,len(cat.for_job(self.job("w"))))

    def test_other_skus_and_counts_are_not_collapsed(self):
        other=template(self.w,"sim-B",1,10000,20,1.)
        multiple=template(self.w,"sim-A",2,3000,20,1.)
        cat=CandidateCatalog((self.a,other,multiple))
        self.assertEqual(set(cat.for_job(self.job("w"))),{self.a,other,multiple})

    def test_candidate_profile_lookup_binds_exact_plan_and_workload(self):
        cat=CandidateCatalog((self.a,self.a,self.b))
        self.assertEqual(cat.counts["distinct"],2)
        self.assertEqual(cat.profiles.lookup(self.a.plan),(self.a,))
        self.assertNotEqual(PlanFingerprint.from_plan(self.a.plan),PlanFingerprint.from_plan(self.b.plan))
        self.assertEqual(cat.for_job(self.job("different",workload(1))),())

    def test_node_index_matches_simple_resource_scan(self):
        _,state,index=self.setup_state()
        indexed=index.query_candidate_nodes(self.a,state)
        full=index.query_candidate_nodes(self.a,state,indexed=False)
        self.assertEqual(indexed,full)
        self.assertEqual(set(indexed.ranked),{"n0000","n0003"})

    def test_gpu_count_filter_rejects_known_insufficient_count(self):
        needs=template(self.w,"sim-A",4,1000,8,.14)
        _,state,index=self.setup_state((needs,),make_inventory(6,2,"roomy"))
        self.assertEqual(index.query_candidate_nodes(needs,state).ranked,())

    def test_numa_and_pcie_domains_are_indexed(self):
        _,_,index=self.setup_state()
        self.assertEqual(set(index.numa["n0000"]),{"d0","d1"})
        self.assertEqual(index.pcie["n0000"],{"n0000/pcie0","n0000/pcie1"})

    def test_network_reachability_uses_managed_domains(self):
        _,_,index=self.setup_state(inventory=make_inventory(10,4,"roomy"))
        self.assertTrue(index.reachable("n0000","n0003",2**30))
        self.assertFalse(index.reachable("n0000","n0009",2**30))

    def test_top_m_reports_truncated_nodes(self):
        _,state,index=self.setup_state()
        result=index.query_candidate_nodes(self.a,state,limit=1)
        self.assertTrue(result.truncated)
        self.assertEqual(len(result.ranked),1)
        self.assertEqual(result.filtered_count,2)
        self.assertTrue(result.dropped_sample)

    def test_delayed_binding_and_symmetry_deduplicate_physical_combinations(self):
        plan=template(self.w,"sim-A",2,1000,8,.10)
        _,state,index=self.setup_state((plan,))
        exact=list(placements(plan,index,SearchBudgetManager(self.exact).start_job(),PlacementAudit()))
        equivalent=list(placements(plan,index,SearchBudgetManager(replace(self.exact,exact_gpu_sets=False)).start_job(),PlacementAudit()))
        self.assertLess(len(equivalent),len(exact))
        self.assertFalse(hasattr(equivalent[0],"placement_id"))
        bound=equivalent[0].bind(plan,state)
        self.assertEqual(len(bound.nodes[0].ranks),2)
        self.assertEqual(len({r.gpu_id for r in bound.nodes[0].ranks}),2)

    def test_multinode_gang_reserves_network_and_all_roles(self):
        gang=template(self.w,"sim-A",1,1000,8,.17,roles=2)
        ledger,state,index=self.setup_state((gang,))
        candidate=self.instance(gang,self.job("gang"),index)
        result=JointPlacementOptimizer.evaluate(candidate.allocation,state)
        self.assertEqual(result.status,"PASS")
        self.assertEqual(len(candidate.allocation.placement.nodes),2)
        self.assertTrue(any(c.key.kind==ResourceKind.BANDWIDTH and c.key.domain_id=="pod0" for c in result.claims))
        lease=ledger.reserve_and_commit(candidate.allocation,state.generation)
        ledger.release(lease.owner_id)
        ledger.validate()

    def test_candidate_cache_preserves_owner_and_measurement_identity(self):
        _,state,index=self.setup_state()
        config=SearchBudgetManager(self.exact)
        concrete=next(placements(self.a,index,config.start_job(),PlacementAudit()))
        cache=CandidateCache(4)
        a=cache.bind(self.a,concrete,self.job("one"),state)
        b=cache.bind(self.a,concrete,self.job("two"),state)
        self.assertEqual(cache.hits,1)
        self.assertIs(a.allocation.placement,b.allocation.placement)
        self.assertIs(a.allocation.requirements,b.allocation.requirements)
        self.assertNotEqual(a.allocation.job,b.allocation.job)

    def test_feasibility_cache_hits_only_in_same_generation(self):
        ledger,state,index=self.setup_state()
        first=self.instance(self.a,self.job("main"),index)
        next_=self.instance(self.a,self.job("peer"),index)
        cache=FeasibilityCache(6)
        self.assertEqual(cache.evaluate(first,state).status,"PASS")
        self.assertEqual(cache.evaluate(next_,state).status,"PASS")
        self.assertEqual(cache.hits,1)
        lease=ledger.reserve_and_commit(first.allocation,state.generation)
        self.assertEqual(cache.evaluate(next_,state).status,"FAIL")
        self.assertEqual(cache.hits,1)
        ledger.release(lease.owner_id)
        self.assertEqual(cache.evaluate(next_,state).status,"PASS")

    def test_indexed_gate_matches_original_including_capacity_conflicts(self):
        ledger,state,index=self.setup_state()
        first=self.instance(self.a,self.job("main"),index)
        peer=self.instance(self.a,self.job("peer"),index)
        for candidate in (first,peer):
            self.assertEqual(JointPlacementOptimizer.evaluate(candidate.allocation,state),
                             JointPlacementOptimizer.evaluate(candidate.allocation,ledger.snapshot()))
        ledger.reserve_and_commit(first.allocation,state.generation)
        self.assertEqual(JointPlacementOptimizer.evaluate(peer.allocation,state),
                         JointPlacementOptimizer.evaluate(peer.allocation,ledger.snapshot()))

    def test_lease_release_updates_only_affected_gpu_domains(self):
        ledger,state,index=self.setup_state()
        selected=self.instance(self.a,self.job("main"),index)
        gpu=selected.allocation.placement.nodes[0].ranks[0].gpu_id
        node=selected.allocation.placement.nodes[0].node_id
        original=state.generation
        lease=ledger.reserve_and_commit(selected.allocation,state.generation)
        index.sync()
        self.assertNotIn(gpu,{g.gpu_id for g in index.free_cards[node]})
        self.assertTrue(all(key.node_id in (node,None) for key in state.changed_since(original)))
        ledger.release(lease.owner_id)
        index.sync()
        self.assertIn(gpu,{g.gpu_id for g in index.free_cards[node]})

    def test_incremental_fragmentation_matches_old_marginal_and_observation(self):
        ledger,state,index=self.setup_state()
        trial=self.instance(self.a,self.job("job"),index)
        p=self.instance(self.a,self.job("synthetic-probe"),index)
        option=GeneratedCandidate(p.allocation,p.prediction(),(p.template.plan.source,))
        pool=(ForecastDemand("target",(option,),2.),ForecastDemand("duplicate",(option,),3.))
        delta=tuple(JointPlacementOptimizer.evaluate(trial.allocation,state).claims)
        before=ledger.snapshot()
        baseline=FragmentationEstimator(pool)
        faster=DemandIndex(state,pool,capacity=4)
        self.assertEqual(len(faster.signatures),1)
        self.assertEqual(faster.observe(),baseline.observe(before))
        got,checked=faster.marginal_loss(trial,delta,None)
        self.assertEqual(got,baseline.marginal_loss(GeneratedCandidate(trial.allocation,trial.prediction(),()),
                                                   before,baseline.observe(before)))
        self.assertEqual(checked,1)
        self.assertEqual(faster.marginal_loss(trial,delta,None),(got,0))
        self.assertEqual(faster.cache.hits,1)
        ledger.reserve_and_commit(trial.allocation,before.generation)
        self.assertEqual(faster.observe(),baseline.observe(ledger.snapshot()))
        ledger.release(trial.allocation.job.job_id)
        self.assertEqual(faster.observe(),baseline.observe(ledger.snapshot()))

    def test_fragmentation_budget_preserves_unknown_cost(self):
        _,state,index=self.setup_state()
        proposal=self.instance(self.a,self.job("job"),index)
        probe=self.instance(self.a,self.job("probe"),index)
        option=GeneratedCandidate(probe.allocation,probe.prediction(),())
        delta=JointPlacementOptimizer.evaluate(proposal.allocation,state).claims
        calculation=DemandIndex(state,(ForecastDemand("d",(option,)),),capacity=3)
        self.assertEqual(calculation.marginal_loss(proposal,delta,0),(None,0))

    def test_fragmentation_pool_version_changes_with_probe_weights(self):
        _,state,index=self.setup_state()
        option=self.instance(self.a,self.job("probe"),index)
        demand=ForecastDemand("d",(GeneratedCandidate(option.allocation,option.prediction(),()),))
        self.assertNotEqual(DemandIndex(state,(demand,),1).version,
                            DemandIndex(state,(replace(demand,weight=2.),),1).version)

    def test_anytime_retains_best_valid_choice_after_count_cut(self):
        _,state,index=self.setup_state()
        small=replace(self.exact,max_candidates_per_job=1)
        catalog=CandidateCatalog((self.a,self.b))
        job=self.job("query")
        first=AnytimeSearch(catalog,index,None,small).search(job,SearchBudgetManager(small))
        self.assertIsNotNone(first.selected)
        self.assertFalse(first.complete)
        self.assertEqual(len(first.evaluations),1)
        self.assertEqual(JointPlacementOptimizer.evaluate(first.selected.allocation,state).status,"PASS")
        further=AnytimeSearch(catalog,index,None,self.exact).search(job,SearchBudgetManager(self.exact))
        self.assertGreaterEqual(further.audit["score_lower_bound"],first.audit["score_lower_bound"])

    def test_zero_clock_budget_never_returns_unchecked_choice(self):
        _,_,index=self.setup_state()
        config=replace(self.exact,per_job_search_budget_ms=0)
        result=AnytimeSearch(CandidateCatalog((self.a,)),index,None,config).search(self.job("request"),SearchBudgetManager(config))
        self.assertIsNone(result.selected)
        self.assertEqual(result.status,"SEARCH_INCOMPLETE")
        self.assertEqual(result.evaluations,())

    def test_queue_aging_orders_old_submission_before_newer_priority(self):
        q=IndexedJobQueue(CandidateCatalog((self.a,)),.10)
        q.submit_batch(0.,((self.job("older"),0.),))
        q.submit_batch(20.,((self.job("newer"),1.),))
        self.assertEqual([row.job.job_id for row in q.scan()],["older","newer"])

    def test_queue_wakes_only_relevant_available_sku_buckets(self):
        q=IndexedJobQueue(CandidateCatalog((self.a,)),.1)
        q.submit_batch(1.,((self.job("waiting"),0.),))
        entry=next(q.scan())
        q.defer(entry)
        self.assertEqual(q.wake_skus(("sim-B",)),0)
        self.assertEqual(q.wake_skus(("sim-A",)),1)
        self.assertEqual(next(q.scan()),entry)

    def test_same_timestamp_submissions_batch_and_waiter_retries_after_release(self):
        inventory=make_inventory(1,1,"roomy")
        cat=CandidateCatalog((self.a,))
        entries=(Submission(0.,self.job("one")),Submission(0.,self.job("two")))
        output,rounds,jobs=replay(ScalableScheduler(inventory,cat,(),self.exact),entries,
                                  horizon_seconds=25.,retry_seconds=.05,max_idle_retries=2)
        self.assertEqual(output["completed"],2)
        self.assertEqual(rounds[0]["arrived_or_reactivated"],2)
        self.assertEqual(rounds[0]["started"],1)
        self.assertEqual(jobs[1]["start"],jobs[0]["finished"])

    def test_idle_topology_refresh_invalidates_resource_view_and_wakes_waiters(self):
        catalog=CandidateCatalog((self.a,))
        sched=ScalableScheduler(self.inventory,catalog,(),self.exact)
        sched.queue.submit_batch(0.,((self.job("pending"),0.),))
        sched.queue.defer(next(sched.queue.scan()))
        with sched.ledger.read() as old:
            generation=old.generation
        incoming=replace(self.inventory,topology_revision="updated-physical-topology")
        self.assertEqual(sched.replace_idle_inventory(incoming,generation,()),1)
        self.assertNotEqual(sched.nodes.state.topology_revision,old.topology_revision)
        with self.assertRaises(GenerationConflict):
            sched.replace_idle_inventory(incoming,generation,())
        self.assertTrue(sched.queue.ready())

    def test_failed_atomic_reservation_and_release_idempotence(self):
        ledger,state,index=self.setup_state()
        one=self.instance(self.a,self.job("occupant"),index)
        two=self.instance(self.a,self.job("second"),index)
        lease=ledger.reserve_and_commit(one.allocation,state.generation)
        original=ledger.snapshot()
        with self.assertRaises(AdmissionRejected):
            ledger.reserve_and_commit(two.allocation,state.generation)
        self.assertEqual(original,ledger.snapshot())
        first=ledger.release(lease.owner_id)
        self.assertEqual(ledger.release(lease.owner_id),first)
        ledger.validate()

    def test_concurrent_generation_conflict(self):
        ledger,state,index=self.setup_state()
        candidates=[self.instance(self.a,self.job(name),index) for name in ("a","b")]
        barrier=Barrier(2)
        generation=state.generation

        def submit(candidate):
            barrier.wait()
            try:
                ledger.reserve_and_commit(candidate.allocation,generation)
                return "COMMITTED"
            except GenerationConflict:
                return "STALE"

        with ThreadPoolExecutor(max_workers=2) as executor:
            self.assertCountEqual(executor.map(submit,candidates),["COMMITTED","STALE"])
        ledger.validate()

    @unittest.skipUnless(os.environ.get("HERA_H28_LARGE_TESTS")=="1","large stress test requires an explicit opt-in")
    def test_stress_1000_jobs(self):
        state,cat,jobs=fixture(125,8,1000,"mixed",28001)
        cfg=replace(self.config,per_job_search_budget_ms=None,scheduling_round_budget_ms=None)
        runner=ScalableScheduler(state,cat,(),cfg)
        summary,_,logs=replay(runner,jobs,horizon_seconds=90000.,retry_seconds=.05,max_idle_retries=3)
        self.assertEqual(len(logs),1000)
        self.assertEqual(summary["completed"],1000)
