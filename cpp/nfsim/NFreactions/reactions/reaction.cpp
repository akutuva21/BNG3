



#include "reaction.hh"
#include "../../NFcore/compartment.hh"
#include "../../../ast/ExpressionBuiltins.hpp"

#include <array>
#include <cmath>
#include <functional>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>


using namespace std;
using namespace NFcore;

namespace {
	thread_local vector<int> complexScratch;
	thread_local vector<pair<int, MappingSet*>> complexMatchScratch;
	thread_local vector<pair<size_t, size_t>> complexRangeScratch;

	MappingSet* selectGroupUniformly(vector<pair<int, MappingSet*>> &byComplex, NfsimRNG &rng)
	{
		if (byComplex.empty()) return nullptr;
		std::sort(byComplex.begin(), byComplex.end(),
				  [](const auto &a, const auto &b) { return a.first < b.first; });
		complexRangeScratch.clear();
		for (size_t i = 0; i < byComplex.size(); ) {
			size_t j = i + 1;
			while (j < byComplex.size() && byComplex[j].first == byComplex[i].first) ++j;
			complexRangeScratch.emplace_back(i, j);
			i = j;
		}
		const unsigned int groupIdx = rng.random_int(0, static_cast<unsigned int>(complexRangeScratch.size()));
		const auto [start, end] = complexRangeScratch[std::min<size_t>(groupIdx, complexRangeScratch.size() - 1)];
		const size_t span = end - start;
		const size_t pick = (span > 1)
			? start + static_cast<size_t>(rng.random_int(0, static_cast<unsigned int>(span)))
			: start;
		return byComplex[pick].second;
	}

	template <typename Container>
	int distinctComplexesOf(Container *container, int size)
	{
		complexScratch.clear();
		if (static_cast<int>(complexScratch.capacity()) < size)
			complexScratch.reserve(size);
		for (int i = 0; i < size; ++i) {
			MappingSet *ms = container->getMappingSetByIndex(i);
			if (!ms || ms->getNumOfMappings() == 0) continue;
			Mapping *mapping = ms->get(0);
			if (mapping && mapping->getMolecule())
				complexScratch.push_back(ReactionClass::complexIdentityKey(mapping->getMolecule()));
		}
		sort(complexScratch.begin(), complexScratch.end());
		return static_cast<int>(unique(complexScratch.begin(), complexScratch.end()) -
				complexScratch.begin());
	}

	// Collect reactant-filter-passing candidates for reactant slot r (optionally
	// deduplicated to one representative per complex when perComplex is true).
	void collectFilteredReactantList(
		TransformationSet *ts, ReactantList *rl, unsigned int r,
		bool perComplex, vector<MappingSet*> &out)
	{
		out.clear();
		if (rl == nullptr || ts == nullptr) return;
		const int sz = rl->size();
		if (sz <= 0) return;
		std::unordered_set<int> seenComplexes;
		for (int i = 0; i < sz; ++i) {
			MappingSet *ms = rl->getMappingSetByIndex(static_cast<unsigned int>(i));
			if (ms == nullptr || ms->getNumOfMappings() == 0) continue;
			Mapping *m0 = ms->get(0);
			if (m0 == nullptr || m0->getMolecule() == nullptr) continue;
			Molecule *mol = m0->getMolecule();
			if (!ts->checkReactantFilters(static_cast<int>(r), mol)) continue;
			if (perComplex) {
				if (!seenComplexes.insert(ReactionClass::complexIdentityKey(mol)).second) continue;
			}
			out.push_back(ms);
		}
	}

	// O(N0 + N1) exact count of valid 2-reactant pairs excluding same-complex
	// (when complex bookkeeping is active) or same-molecule collisions.
	double countValidTwoReactantPairs(
		TransformationSet *ts, ReactantList *rl0, ReactantList *rl1,
		bool perComplex0, bool perComplex1)
	{
		if (ts == nullptr || rl0 == nullptr || rl1 == nullptr) return 0.0;
		vector<MappingSet*> c0, c1;
		collectFilteredReactantList(ts, rl0, 0, perComplex0, c0);
		collectFilteredReactantList(ts, rl1, 1, perComplex1, c1);
		if (c0.empty() || c1.empty()) return 0.0;

		const bool byComplex = ts->getComplexBookkeeping();
		std::unordered_map<int, std::size_t> keyCount0;
		keyCount0.reserve(c0.size());
		for (MappingSet *ms : c0) {
			Molecule *mol = ms->get(0)->getMolecule();
			const int key = byComplex ? ReactionClass::complexIdentityKey(mol) : mol->getUniqueID();
			++keyCount0[key];
		}
		std::size_t invalid = 0;
		for (MappingSet *ms : c1) {
			Molecule *mol = ms->get(0)->getMolecule();
			const int key = byComplex ? ReactionClass::complexIdentityKey(mol) : mol->getUniqueID();
			auto it = keyCount0.find(key);
			if (it != keyCount0.end()) invalid += it->second;
		}
		const std::size_t total = c0.size() * c1.size();
		return total > invalid ? static_cast<double>(total - invalid) : 0.0;
	}

	// Return true iff at least one reactant tuple passes reactant filters,
	// molecularity, and product/transport filters. Iterates lazily over
	// reactant lists so the common case returns in O(1) with zero allocations.
	bool hasValidMultiReactantTuple(
		TransformationSet *ts, ReactantList **reactantLists,
		unsigned int nReactants, const bool *isPop, const int *identicalPopCorr)
	{
		if (ts == nullptr || reactantLists == nullptr || nReactants == 0) return false;
		for (unsigned int r = 0; r < nReactants; ++r) {
			if (reactantLists[r] == nullptr || reactantLists[r]->size() <= 0) return false;
			if (isPop[r]) {
				const int pop = reactantLists[r]->getPopulation() - identicalPopCorr[r];
				if (pop <= 0) return false;
			}
		}
		const bool checkReactant = ts->hasReactantFilters();
		const bool checkProd = ts->hasProductFilters() || ts->hasMoveTransform();

		// Fast path for bimolecular rules without product/move filters or
		// product-side molecularity checks: lazily probe in O(1) best case
		// and deduplicate tested slot-0 keys for O(N0 + N1) worst case.
		if (nReactants == 2 && !checkProd && !ts->hasProductSideChecks()) {
			const bool byComplex = ts->getComplexBookkeeping();
			ReactantList *rl0 = reactantLists[0];
			ReactantList *rl1 = reactantLists[1];
			const int sz0 = rl0->size();
			const int sz1 = rl1->size();
			std::unordered_set<int> triedKeys0;
			MappingSet *pair[2] = {nullptr, nullptr};
			for (int i = 0; i < sz0; ++i) {
				MappingSet *ms0 = rl0->getMappingSetByIndex(static_cast<unsigned int>(i));
				if (ms0 == nullptr || ms0->getNumOfMappings() == 0) continue;
				Mapping *m0 = ms0->get(0);
				if (m0 == nullptr || m0->getMolecule() == nullptr) continue;
				Molecule *mol0 = m0->getMolecule();
				if (checkReactant && !ts->checkReactantFilters(0, mol0)) continue;
				const int key0 = byComplex ? ReactionClass::complexIdentityKey(mol0) : mol0->getUniqueID();
				if (i > 0 && !triedKeys0.insert(key0).second) continue;
				if (i == 0) triedKeys0.insert(key0);
				pair[0] = ms0;
				for (int j = 0; j < sz1; ++j) {
					MappingSet *ms1 = rl1->getMappingSetByIndex(static_cast<unsigned int>(j));
					if (ms1 == nullptr || ms1->getNumOfMappings() == 0) continue;
					Mapping *m1 = ms1->get(0);
					if (m1 == nullptr || m1->getMolecule() == nullptr) continue;
					Molecule *mol1 = m1->getMolecule();
					if (checkReactant && !ts->checkReactantFilters(1, mol1)) continue;
					pair[1] = ms1;
					if (ts->checkMolecularity(pair)) return true;
				}
			}
			return false;
		}

		vector<MappingSet*> tuple(nReactants, nullptr);
		std::function<bool(unsigned int)> search = [&](unsigned int r) -> bool {
			if (r == nReactants) {
				if (!ts->checkMolecularity(tuple.data())) return false;
				if (checkProd && !ts->checkProductFilters(tuple.data())) return false;
				return true;
			}
			ReactantList *rl = reactantLists[r];
			const int sz = rl->size();
			for (int i = 0; i < sz; ++i) {
				MappingSet *ms = rl->getMappingSetByIndex(static_cast<unsigned int>(i));
				if (ms == nullptr || ms->getNumOfMappings() == 0) continue;
				Mapping *m0 = ms->get(0);
				if (m0 == nullptr || m0->getMolecule() == nullptr) continue;
				if (checkReactant && !ts->checkReactantFilters(static_cast<int>(r), m0->getMolecule())) continue;
				tuple[r] = ms;
				if (search(r + 1)) return true;
			}
			return false;
		};
		return search(0);
	}
}

int NFcore::countDistinctComplexes(ReactantList *rl, const System *sys)
{
	if (!rl->mayShareComplexes()) return rl->size();
	uint64_t topoGen = sys ? sys->getComplexTopologyGeneration() : 0;
	int count = 0;
	if (!(sys && rl->getCachedDistinctComplexCount(topoGen, count))) {
		count = distinctComplexesOf(rl, rl->size());
		if (sys) rl->setCachedDistinctComplexCount(topoGen, count);
	}
	// bngsim: every match in a complex of its own; see mayShareComplexes()
	if (sys && count == rl->size()) rl->noteDistinctComplexes(topoGen);
	return count;
}

int NFcore::countDistinctComplexes(ReactantTree *tree, const System *sys)
{
	if (!tree->mayShareComplexes()) return tree->size();
	uint64_t topoGen = sys ? sys->getComplexTopologyGeneration() : 0;
	int count = 0;
	if (!(sys && tree->getCachedDistinctComplexCount(topoGen, count))) {
		count = distinctComplexesOf(tree, tree->size());
		if (sys) tree->setCachedDistinctComplexCount(topoGen, count);
	}
	// bngsim: every match in a complex of its own; see mayShareComplexes()
	if (sys && count == tree->size()) tree->noteDistinctComplexes(topoGen);
	return count;
}

double NFcore::perComplexRateFactorSum(ReactantTree *tree)
{
	set<int> seen;
	double sum = 0.0;
	for (int i = 0; i < tree->size(); ++i) {
		MappingSet *ms = tree->getMappingSetByIndex(i);
		if (!ms || ms->getNumOfMappings() == 0) continue;
		Mapping *mapping = ms->get(0);
		if (!mapping || !mapping->getMolecule()) continue;
		if (seen.insert(ReactionClass::complexIdentityKey(mapping->getMolecule())).second)
			sum += tree->getRateFactor(i);
	}
	return sum;
}

void NFcore::collectReactantRepresentatives(ReactantList *rl, bool perComplex,
		vector<MappingSet*> &out, vector<int> *flatIndices)
{
	out.clear();
	if (flatIndices) flatIndices->clear();
	if (!perComplex || !rl->mayShareComplexes()) {
		for (int i = 0; i < rl->size(); ++i) {
			MappingSet *ms = rl->getMappingSetByIndex(i);
			if (ms) {
				out.push_back(ms);
				if (flatIndices) flatIndices->push_back(i);
			}
		}
		return;
	}

	set<int> seen;
	for (int i = 0; i < rl->size(); ++i) {
		MappingSet *ms = rl->getMappingSetByIndex(i);
		if (!ms || ms->getNumOfMappings() == 0) continue;
		Mapping *mapping = ms->get(0);
		if (!mapping || !mapping->getMolecule()) continue;
		if (seen.insert(ReactionClass::complexIdentityKey(mapping->getMolecule())).second) {
			out.push_back(ms);
			if (flatIndices) flatIndices->push_back(i);
		}
	}
}

void NFcore::collectReactantRepresentatives(ReactantTree *tree, bool perComplex,
		vector<MappingSet*> &out, vector<int> *flatIndices)
{
	out.clear();
	if (flatIndices) flatIndices->clear();
	if (!perComplex || !tree->mayShareComplexes()) {
		for (int i = 0; i < tree->size(); ++i) {
			MappingSet *ms = tree->getMappingSetByIndex(i);
			if (ms) {
				out.push_back(ms);
				if (flatIndices) flatIndices->push_back(i);
			}
		}
		return;
	}

	set<int> seen;
	for (int i = 0; i < tree->size(); ++i) {
		MappingSet *ms = tree->getMappingSetByIndex(i);
		if (!ms || ms->getNumOfMappings() == 0) continue;
		Mapping *mapping = ms->get(0);
		if (!mapping || !mapping->getMolecule()) continue;
		if (seen.insert(ReactionClass::complexIdentityKey(mapping->getMolecule())).second) {
			out.push_back(ms);
			if (flatIndices) flatIndices->push_back(i);
		}
	}
}

void NFcore::pickPerComplexFromTree(ReactantTree *tree, MappingSet *&ms, double targetValue)
{
	set<int> seen;
	double cumulative = 0.0;
	MappingSet *lastRep = 0;
	for (int i = 0; i < tree->size(); ++i) {
		MappingSet *candidate = tree->getMappingSetByIndex(i);
		if (!candidate || candidate->getNumOfMappings() == 0) continue;
		Mapping *mapping = candidate->get(0);
		if (!mapping || !mapping->getMolecule()) continue;
		if (!seen.insert(ReactionClass::complexIdentityKey(mapping->getMolecule())).second) continue;
		lastRep = candidate;
		cumulative += tree->getRateFactor(i);
		if (targetValue <= cumulative) {
			ms = candidate;
			return;
		}
	}
	if (lastRep != 0) {
		ms = lastRep;
	}
}

void NFcore::pickRandomPerComplex(ReactantList *rl, MappingSet *&ms, NfsimRNG &rng)
{
	if (!rl->mayShareComplexes()) {
		rl->pickRandom(ms, rng);
		return;
	}
	const int sz = rl->size();
	if (sz <= 0) {
		rl->pickRandom(ms, rng);
		return;
	}
	complexMatchScratch.clear();
	if (static_cast<int>(complexMatchScratch.capacity()) < sz)
		complexMatchScratch.reserve(static_cast<size_t>(sz));
	for (int i = 0; i < sz; ++i) {
		MappingSet *cand = rl->getMappingSetByIndex(i);
		if (!cand || cand->getNumOfMappings() == 0) continue;
		Mapping *mapping = cand->get(0);
		if (!mapping || !mapping->getMolecule()) continue;
		complexMatchScratch.emplace_back(
			ReactionClass::complexIdentityKey(mapping->getMolecule()), cand);
	}
	MappingSet *selected = selectGroupUniformly(complexMatchScratch, rng);
	if (selected == nullptr) {
		rl->pickRandom(ms, rng);
		return;
	}
	ms = selected;
}




FunctionalRxnClass::FunctionalRxnClass(string name, GlobalFunction *gf, TransformationSet *transformationSet, System *s) :
	BasicRxnClass(name,1,"",transformationSet,s)
{
	this->reactionType = ReactionClass::OBS_DEPENDENT_RXN;
	this->cf=0;
	this->gf=gf;
	for(int vr=0; vr<gf->getNumOfVarRefs(); vr++) {
		if(gf->getVarRefType(vr)=="Observable") {
			Observable *obs = s->getObservableByName(gf->getVarRefName(vr));
			obs->addDependentRxn(this);
		} else if(gf->getVarRefType(vr)=="Time") {
			// Time is read through GlobalFunction's live System pointer and
			// changes on every NFsim step; it has no observable dependency to
			// register for propensity invalidation.
			continue;
		} else {
			cerr<<"When creating a FunctionalRxnClass of name: "+name+" you provided a function that\n";
			cerr<<"depends on an observable type that I can't yet handle! (which is "+gf->getVarRefType(vr)+"\n";
			cerr<<"try using type: 'MoleculeObservable' for now.\n";
			cerr<<"quiting..."<<endl; throw std::runtime_error("NFsim Reaction error at line 185");
		}
	}
}

FunctionalRxnClass::FunctionalRxnClass(string name, CompositeFunction *cf, TransformationSet *transformationSet, System *s) :
	BasicRxnClass(name,1, "", transformationSet,s)
{
	this->reactionType = ReactionClass::OBS_DEPENDENT_RXN;
	this->gf=0;
	this->cf=cf;
	this->cf->setGlobalObservableDependency(this,s);
}


FunctionalRxnClass::~FunctionalRxnClass() {};

double FunctionalRxnClass::update_a() {
	if (useRuleMonkey) {
		a = exactRuleMonkey_a();
		return a;
	}
	//cout<<"udpating a"<<endl;
	if(this->onTheFlyObservables==false) {
		cerr<<"Warning!!  You have on the fly observables turned off, but you are using functional\n";
		cerr<<"reactions which depend on observables.  Therefore, you cannot turn off onTheFlyObservables!\n";
		cerr<<"exiting now."<<endl;
		throw std::runtime_error("NFsim Reaction error at line 208");
	}



	//	cout<<"here"<<endl;
	if(gf!=0) {
	//	cout<<"in here"<<endl;
		// AS-2021
		if(gf->fileFunc==true) {
			gf->fileUpdate();
		}
		// AS-2021
		a=FuncFactory::Eval(gf->p);
	} else if(cf!=0) {
		if (reactantCountBuffer.size() != n_reactants) {
			reactantCountBuffer.resize(n_reactants);
		}
		for(unsigned int r=0; r<n_reactants; r++) {
			reactantCountBuffer[r] = (int)getCorrectedReactantCount(r);
		}
		int *reactantCountsPtr = (n_reactants > 0) ? &reactantCountBuffer[0] : 0;
		a=cf->evaluateOn(0,0, reactantCountsPtr, n_reactants);
	//	cout<<"and here"<<endl;
	} else {
		cout<<"Error!  Functional rxn is not properly initialized, but is being used!"<<endl;
		throw std::runtime_error("NFsim Reaction error at line 234");
	}

	// FunctionalRxnClass is constructed with baseRate=1, so the constructor's
	// symmetry correction is otherwise lost for ordinary functional rates.
	// TotalRate already states the complete macroscopic propensity and must not
	// receive either reaction-center symmetry or compartment volume scaling.
	if (!this->totalRateFlag)
	{
		a *= this->volumeConversionFactor;
		a *= this->baseRate;
	}

	if(a<0) {
		std::ostringstream message;
		message << "NFsim functional reaction '" << name
				<< "' produced a negative propensity (here " << a
				<< "); reaction propensities must be non-negative";
		if (cf != nullptr) {
			cf->printDetails(system);
		} else if (gf != nullptr) {
			gf->printDetails(system);
		}
		throw std::domain_error(message.str());
	}


	// check here for the total rate flag - if this is set to true, then
	// use the rate exactly as given by the function, but if it is false,
	// then we have to multiply here by the reactant counts
	if(!this->totalRateFlag) {
		for(unsigned int i=0; i<n_reactants; i++)
			a*=(double)getCorrectedReactantCount(i);
		a *= siblingComplexScaleFactor();
	}
	else if (a > 0.0)
	{
		// Check that we have at least one valid set of reactants!
		if (n_reactants >= 2) {
			if (!hasValidMultiReactantTuple(
					transformationSet, reactantLists, n_reactants,
					isPopulationType, identicalPopCountCorrection)) {
				a = 0.0;
			}
		} else if (n_reactants == 1) {
			const int count0 = (cf != 0 && !reactantCountBuffer.empty())
				? reactantCountBuffer[0]
				: getCorrectedReactantCount(0);
			if (count0 == 0) {
				a = 0.0;
			}
		}
	}
	
	return a;
}

void FunctionalRxnClass::printDetails() const {

	string trate = "off";
	if(this->totalRateFlag) trate = "on";

	if(gf!=0) {
		// AS-2021
		if (gf->fileFunc==true) {
			gf->fileUpdate();
		}
		// AS-2021
		cout<<"ReactionClass: " << name <<"  ( baseFunction="<<gf->getNiceName()<<"="<<FuncFactory::Eval(gf->p)<<",  a="<<a<<", fired="<<fireCounter<<" times, TotalRate="<<trate<<" )"<<endl;
	} else if(cf!=0) {
		int * reactantCounts = new int[this->n_reactants];
		for(unsigned int r=0; r<n_reactants; r++) {
			reactantCounts[r]=getCorrectedReactantCount(r);
		}
		double value=cf->evaluateOn(0,0, reactantCounts, n_reactants);
		delete [] reactantCounts;
		cout<<"ReactionClass: " << name <<"  ( baseFunction="<<cf->getName()<<"="<<value<<",  a="<<a<<", fired="<<fireCounter<<" times, TotalRate="<<trate<<" )"<<endl;

	}

	for(unsigned int r=0; r<n_reactants; r++)
	{
		cout<<"      -"<< this->reactantTemplates[r]->getMoleculeTypeName();
		cout<<"	(count="<< this->getReactantCount(r) <<")."<<endl;
	}
	if(n_reactants==0)
		cout<<"      >No Reactants: so this rule either creates new species or does nothing."<<endl;
}









MMRxnClass::MMRxnClass(string name, double kcat, double Km, TransformationSet *transformationSet,System *s) :
	BasicRxnClass(name,1,"",transformationSet,s)
{
	this->Km = Km;
	this->kcat = kcat;
	this->sFree=0;
	this->kcatParameterName = "";
	this->kmParameterName = "";
	if(n_reactants!=2) {
		cerr<<"You have tried to create a reaction with a Michaelis-Menten rate law (named: '"+name+"'\n')";
		cerr<<"but you don't have the correct number of reactants!  Michaelis-Menten reactions require\n";
		cerr<<"exactly 2 reactants.  A substrate (always given first) and an enzyme (always given second)\n";
		cerr<<"Read your tutorial next time... now I will quit."<<endl;
		throw std::runtime_error("NFsim Reaction error at line 340");
	}
}
MMRxnClass::MMRxnClass(string name, double kcat, double Km, TransformationSet *transformationSet,System *s,
		const string& kcatParameterName, const string& kmParameterName) :
	BasicRxnClass(name,1,"",transformationSet,s)
{
	this->Km = Km;
	this->kcat = kcat;
	this->sFree=0;
	this->kcatParameterName = kcatParameterName;
	this->kmParameterName = kmParameterName;
	if(n_reactants!=2) {
		cerr<<"You have tried to create a reaction with a Michaelis-Menten rate law (named: '"+name+"'\n')";
		cerr<<"but you don't have the correct number of reactants!  Michaelis-Menten reactions require\n";
		cerr<<"exactly 2 reactants.  A substrate (always given first) and an enzyme (always given second)\n";
		cerr<<"Read your tutorial next time... now I will quit."<<endl;
		throw std::runtime_error("NFsim Reaction error at line 357");
	}
}

void MMRxnClass::setRateParameterNames(const string& kcatName, const string& kmName) {
	this->kcatParameterName = kcatName;
	this->kmParameterName = kmName;
}

void MMRxnClass::setRateExpressions(std::function<double()> kcatExpr, std::function<double()> kmExpr) {
	this->kcatExpression = std::move(kcatExpr);
	this->kmExpression = std::move(kmExpr);
}

void MMRxnClass::resetBaseRateFromSystemParamter() {
	// Refresh parameter-backed or expression-backed kcat/Km so setParameter()+update()
	// rescales the propensity instead of leaving load-time constants frozen.
	bool refreshed = false;
	if (kcatExpression) {
		const double val = kcatExpression();
		if (!std::isfinite(val) || val < 0.0) {
			throw std::runtime_error("NFsim MM kcat must remain finite and nonnegative: " + name);
		}
		kcat = val;
		refreshed = true;
	} else if (!kcatParameterName.empty()) {
		double *value = system->getParameterPtr(kcatParameterName);
		if (value == 0) {
			cerr << "Warning! MM reaction '" << name << "': kcat parameter '" << kcatParameterName << "' does not exist; keeping value " << kcat << "." << endl;
		} else {
			if (!std::isfinite(*value) || *value < 0.0) {
				throw std::runtime_error("NFsim MM kcat must remain finite and nonnegative: " + name);
			}
			kcat = *value;
			refreshed = true;
		}
	}
	if (kmExpression) {
		const double val = kmExpression();
		if (!std::isfinite(val) || val < 0.0) {
			throw std::runtime_error("NFsim MM Km must remain finite and nonnegative: " + name);
		}
		Km = val;
		refreshed = true;
	} else if (!kmParameterName.empty()) {
		double *value = system->getParameterPtr(kmParameterName);
		if (value == 0) {
			cerr << "Warning! MM reaction '" << name << "': Km parameter '" << kmParameterName << "' does not exist; keeping value " << Km << "." << endl;
		} else {
			if (!std::isfinite(*value) || *value < 0.0) {
				throw std::runtime_error("NFsim MM Km must remain finite and nonnegative: " + name);
			}
			Km = *value;
			refreshed = true;
		}
	}
	if (refreshed) update_a();
}

MMRxnClass::~MMRxnClass() {};

double FunctionalRxnClass::exactRuleMonkey_a()
{
	if(this->onTheFlyObservables==false) {
		cerr<<"Warning!!  You have on the fly observables turned off, but you are using functional\n";
		cerr<<"reactions which depend on observables.  Therefore, you cannot turn off onTheFlyObservables!\n";
		cerr<<"exiting now."<<endl;
		exit(1);
	}

	double rate = 0.0;
	if(gf!=0) {
		if(gf->fileFunc==true) {
			gf->fileUpdate();
		}
		rate = FuncFactory::Eval(gf->p);
	} else if(cf!=0) {
		if (reactantCountBuffer.size() != n_reactants) {
			reactantCountBuffer.resize(n_reactants);
		}
		for(unsigned int r=0; r<n_reactants; r++) {
			reactantCountBuffer[r] = (int)getReactantCount(r);
		}
		int *reactantCountsPtr = (n_reactants > 0) ? &reactantCountBuffer[0] : 0;
		rate = cf->evaluateOn(0,0, reactantCountsPtr, n_reactants);
	} else {
		cout<<"Error!  Functional rxn is not properly initialized, but is being used!"<<endl;
		exit(1);
	}

	rate *= this->volumeConversionFactor;
	if (!this->totalRateFlag) {
		rate *= this->baseRate;
	}

	if (!std::isfinite(rate) || rate < 0.0) {
		cerr<<"Error: RuleMonkey mode refused invalid rate ("<<rate<<") for functional rxn '"<<name<<"'."<<endl;
		exit(1);
	}

	if (this->totalRateFlag) {
		for(unsigned int i=0; i<n_reactants; i++) {
			if(getCorrectedReactantCount(i)==0) {
				return 0.0;
			}
		}
		return rate;
	}

	return rate * ruleMonkeyCombinationCount() * siblingComplexScaleFactor();
}

double MMRxnClass::exactRuleMonkey_a()
{
	// Match RuleMonkey 3.x (compute_propensity MM branch):
	//   - Apply symmetry_factor to the transformed reactant count (usually S).
	//   - Refuse negative or non-finite Km / kcat.
	//   - Handle the Km == 0 removable singularity as kcat * min(S, E).
	//   - Apply reactant compartment conversion (volumeConversionFactor) and
	//     siblingComplexScaleFactor(), matching MMRxnClass::update_a().
	bool symOnEnzyme = contextCountsPerComplex[0] && !contextCountsPerComplex[1];
	double S = (double)getCorrectedReactantCount(0) * (symOnEnzyme ? 1.0 : this->baseRate);
	double E = (double)getCorrectedReactantCount(1) * (symOnEnzyme ? this->baseRate : 1.0);
	if (S <= 0.0 || E <= 0.0) {
		sFree = 0.0;
		return 0.0;
	}
	if (!std::isfinite(Km) || Km < 0.0 || !std::isfinite(kcat) || kcat < 0.0) {
		throw std::domain_error(
			"RuleMonkey mode refused invalid Michaelis-Menten parameters for rxn '" + name + "'");
	}
	double rate = 0.0;
	if (Km == 0.0) {
		sFree = (S > E) ? (S - E) : 0.0;
		rate = kcat * std::min(S, E);
	} else {
		double b = S - Km - E;
		double q = std::sqrt(b*b + 4.0*Km*S);
		sFree = (b >= 0.0) ? (0.5 * (b + q)) : ((2.0 * Km * S) / (q - b));
		rate = bng::ast::builtins::evaluateMichaelisMenten4(kcat, Km, S, E);
	}
	rate *= volumeConversionFactor * siblingComplexScaleFactor();
	if (!std::isfinite(rate) || rate < 0.0) {
		return 0.0;
	}
	return rate;
}

double MMRxnClass::update_a()
{
	if (useRuleMonkey) {
		a = exactRuleMonkey_a();
		return a;
	}
	// See FunctionalRxnClass::update_a() -- an MMRxnClass is likewise built with
	// baseRate=1 and never calls setBaseRate(), so baseRate carries the reaction
	// center symmetry correction.  BNG emits symmetry_factor with an MM rate law
	// whenever the substrate pattern has a non-trivial automorphism.
	const double rawS = (double)getCorrectedReactantCount(0);
	double S = rawS * this->baseRate;
	double E = (double)getCorrectedReactantCount(1);
	if (n_reactants == 2 && !isPopulationType[0] && !isPopulationType[1] && rawS > 0.0 && E > 0.0) {
		const double validPairs = countValidTwoReactantPairs(
			transformationSet, reactantLists[0], reactantLists[1],
			countsOncePerComplex(0), countsOncePerComplex(1));
		if (validPairs <= 0.0) {
			a = 0.0;
			return a;
		}
		E = validPairs / rawS;
	}
	a = bng::ast::builtins::evaluateMichaelisMenten4(kcat, Km, S, E);
	if (!std::isfinite(a) || a < 0.0) {
		a = 0.0;
	}
	sFree = 0.0;
	// Reactant compartment conversion (Rxn.pm unit_conversion): MM is a
	// concentration-based law, so the count propensity needs the same
	// 1/product(remaining sizes) factor as Basic/Sat/Hill.
	a *= volumeConversionFactor;
	a *= siblingComplexScaleFactor();
	return a;
}

void MMRxnClass::printDetails() const {
	cout<<"ReactionClass: " << name <<"  ( Km="<<Km<<", kcat="<<kcat<<",  a="<<a<<", fired="<<fireCounter<<" times )"<<endl;
	for(unsigned int r=0; r<n_reactants; r++)
	{
		cout<<"      -"<< this->reactantTemplates[r]->getMoleculeTypeName();
		cout<<"	(count="<< this->getReactantCount(r) <<")."<<endl;
	}
	if(n_reactants==0)
		cout<<"      >No Reactants: so this rule either creates new species or does nothing."<<endl;
}









SatRxnClass::SatRxnClass(string name, vector<double> saturationConstants,
                         TransformationSet *transformationSet, System *s) :
    BasicRxnClass(name, 1, "", transformationSet, s),
    saturationConstants(std::move(saturationConstants))
{
    if (this->saturationConstants.size() < 2 ||
        this->saturationConstants.size() > static_cast<std::size_t>(n_reactants) + 1 ||
        n_reactants == 0) {
        cerr << "Saturation reactions require at least two constants and no more "
             << "constants than reactants plus one!" << endl;
        throw std::runtime_error("NFsim Reaction error at line 485");
    }
    for (const double constant : this->saturationConstants) {
        if (!std::isfinite(constant) || constant < 0.0) {
            cerr << "Saturation reaction constants must be finite and nonnegative!" << endl;
            throw std::runtime_error("NFsim Reaction error at line 490");
        }
    }
}

SatRxnClass::~SatRxnClass() {}

void SatRxnClass::setConstantParameterNames(const vector<string>& names) {
	constantParameterNames = names;
}

void SatRxnClass::setConstantExpressions(std::vector<std::function<double()>> exprs) {
	constantExpressions = std::move(exprs);
}

void SatRxnClass::resetBaseRateFromSystemParamter() {
	bool refreshed = false;
	for (size_t i = 0; i < saturationConstants.size(); ++i) {
		if (i < constantExpressions.size() && constantExpressions[i]) {
			const double val = constantExpressions[i]();
			if (!std::isfinite(val) || val < 0.0) {
				throw std::runtime_error("NFsim Sat constant must remain finite and nonnegative: " + name);
			}
			saturationConstants[i] = val;
			refreshed = true;
			continue;
		}
		if (i < constantParameterNames.size() && !constantParameterNames[i].empty()) {
			double *value = system->getParameterPtr(constantParameterNames[i]);
			if (value == 0) {
				cerr << "Warning! Sat reaction '" << name << "': parameter '" << constantParameterNames[i] << "' does not exist; keeping value " << saturationConstants[i] << "." << endl;
				continue;
			}
			if (!std::isfinite(*value) || *value < 0.0) {
				throw std::runtime_error("NFsim Sat constant must remain finite and nonnegative: " + name);
			}
			saturationConstants[i] = *value;
			refreshed = true;
		}
	}
	if (refreshed) update_a();
}

double SatRxnClass::update_a()
{
    // BNG2's Sat(k0,K1,...,KN) law is a total rate:
    //   k0 * prod_i S_i / prod_i (K_i + S_i)
    // where the first N reactants receive saturation denominators and any
    // remaining reactants remain ordinary multiplicative factors.
    double rate = saturationConstants.front();
    const std::size_t denominatorCount = saturationConstants.size() - 1;
    double pairAdjustedSecond = -1.0;
    if (n_reactants == 2 && !isPopulationType[0] && !isPopulationType[1]) {
        const double s0 = static_cast<double>(getCorrectedReactantCount(0));
        if (s0 <= 0.0) {
            a = 0.0;
            return a;
        }
        const double validPairs = countValidTwoReactantPairs(
            transformationSet, reactantLists[0], reactantLists[1],
            countsOncePerComplex(0), countsOncePerComplex(1));
        if (validPairs <= 0.0) {
            a = 0.0;
            return a;
        }
        pairAdjustedSecond = validPairs / s0;
    }
    for (unsigned int i = 0; i < n_reactants; ++i) {
        const double count = (i == 1 && pairAdjustedSecond >= 0.0)
            ? pairAdjustedSecond
            : static_cast<double>(getCorrectedReactantCount(i));
        if (i < denominatorCount) {
            const double denominator = saturationConstants[i + 1] + count;
            if (denominator <= 0.0 || !std::isfinite(denominator)) {
                a = 0.0;
                return a;
            }
            rate *= count / denominator;
        } else {
            rate *= count;
        }
    }
    // The statistical factor of identical reactants is a property of the
    // rule's reactants, not of the rate law's shape.  The reaction-center
    // constructor folds it into the base rate for every rate law type, and
    // canonical BNG2 writes it as a prefix on the rate law for every rate
    // law type as well, so the saturating builtins have to carry it too.
    a = rate * volumeConversionFactor * baseRate * siblingComplexScaleFactor();
    if (!std::isfinite(a) || a < 0.0) a = 0.0;
    return a;
}

double SatRxnClass::exactRuleMonkey_a()
{
    return update_a();
}

void SatRxnClass::printDetails() const {
    cout << "ReactionClass: " << name << "  ( Sat=";
    for (std::size_t i = 0; i < saturationConstants.size(); ++i) {
        if (i != 0) cout << ",";
        cout << saturationConstants[i];
    }
    cout << ",  a=" << a << ", fired=" << fireCounter << " times )" << endl;
    for (unsigned int r = 0; r < n_reactants; ++r) {
        cout << "      -" << this->reactantTemplates[r]->getMoleculeTypeName();
        cout << "\t(count=" << this->getReactantCount(r) << ")." << endl;
    }
}

HillRxnClass::HillRxnClass(string name, double vmax, double kh, double exponent,
                           TransformationSet *transformationSet, System *s) :
    BasicRxnClass(name, 1, "", transformationSet, s),
    vmax(vmax), kh(kh), exponent(exponent)
{
    if (n_reactants == 0 || !std::isfinite(this->vmax) ||
        !std::isfinite(this->kh) || !std::isfinite(this->exponent) ||
        this->vmax < 0.0 || this->kh < 0.0 || this->exponent < 0.0) {
        cerr << "Hill reactions require finite, nonnegative constants and at least one "
             << "reactant!" << endl;
        throw std::runtime_error("NFsim Reaction error at line 588");
    }
}

HillRxnClass::~HillRxnClass() {}

void HillRxnClass::setConstantParameterNames(const vector<string>& names) {
	constantParameterNames = names;
}

void HillRxnClass::setConstantExpressions(std::vector<std::function<double()>> exprs) {
	constantExpressions = std::move(exprs);
}

void HillRxnClass::resetBaseRateFromSystemParamter() {
	bool refreshed = false;
	auto refreshSlot = [&](size_t idx, double &target) {
		if (idx < constantExpressions.size() && constantExpressions[idx]) {
			const double val = constantExpressions[idx]();
			if (!std::isfinite(val) || val < 0.0) {
				throw std::runtime_error("NFsim Hill constant must remain finite and nonnegative: " + name);
			}
			target = val;
			refreshed = true;
			return;
		}
		if (idx < constantParameterNames.size() && !constantParameterNames[idx].empty()) {
			double *valPtr = system->getParameterPtr(constantParameterNames[idx]);
			if (valPtr == 0) {
				cerr << "Warning! Hill reaction '" << name << "': parameter '" << constantParameterNames[idx] << "' does not exist; keeping value " << target << "." << endl;
			} else {
				if (!std::isfinite(*valPtr) || *valPtr < 0.0) {
					throw std::runtime_error("NFsim Hill constant must remain finite and nonnegative: " + name);
				}
				target = *valPtr;
				refreshed = true;
			}
		}
	};
	refreshSlot(0, vmax);
	refreshSlot(1, kh);
	refreshSlot(2, exponent);
	if (refreshed) update_a();
}

double HillRxnClass::update_a()
{
    // BNG2's Hill(Vmax,Kh,n) law saturates the first reactant and leaves
    // additional reactants as ordinary multiplicative factors.
    const double substrate = static_cast<double>(getCorrectedReactantCount(0));
    if (substrate <= 0.0 || !std::isfinite(substrate)) {
        a = 0.0;
        return a;
    }
    if (kh > 0.0) {
        if (exponent == 0.0) {
            a = 0.5 * vmax;
        } else {
            const double logRatio = exponent * (std::log(substrate) - std::log(kh));
            if (std::isnan(logRatio)) {
                a = 0.0;
                return a;
            }
            if (logRatio >= 0.0) {
                a = vmax / (1.0 + std::exp(-logRatio));
            } else {
                const double e = std::exp(logRatio);
                a = vmax * (e / (1.0 + e));
            }
        }
    } else if (kh == 0.0) {
        if (exponent > 0.0) {
            a = vmax;
        } else if (exponent == 0.0) {
            a = 0.5 * vmax;
        } else {
            a = 0.0;
            return a;
        }
    } else {
        const double substratePower = std::pow(substrate, exponent);
        const double thresholdPower = std::pow(kh, exponent);
        const double denominator = thresholdPower + substratePower;
        if (denominator <= 0.0 || !std::isfinite(denominator)) {
            a = 0.0;
            return a;
        }
        a = vmax * substratePower / denominator;
    }
    if (n_reactants == 2 && !isPopulationType[0] && !isPopulationType[1]) {
        if (substrate <= 0.0) {
            a = 0.0;
            return a;
        }
        const double validPairs = countValidTwoReactantPairs(
            transformationSet, reactantLists[0], reactantLists[1],
            countsOncePerComplex(0), countsOncePerComplex(1));
        if (validPairs <= 0.0) {
            a = 0.0;
            return a;
        }
        a *= (validPairs / substrate);
    } else {
        for (unsigned int i = 1; i < n_reactants; ++i) {
            a *= static_cast<double>(getCorrectedReactantCount(i));
        }
    }
    // The statistical factor of identical reactants is a property of the
    // rule's reactants, not of the rate law's shape.  The reaction-center
    // constructor folds it into the base rate for every rate law type, and
    // canonical BNG2 writes it as a prefix on the rate law for every rate
    // law type as well, so the saturating builtins have to carry it too.
    a *= volumeConversionFactor * baseRate * siblingComplexScaleFactor();
    if (!std::isfinite(a) || a < 0.0) a = 0.0;
    return a;
}

double HillRxnClass::exactRuleMonkey_a()
{
    return update_a();
}

void HillRxnClass::printDetails() const {
    cout << "ReactionClass: " << name << "  ( Hill=" << vmax << "," << kh
         << "," << exponent << ",  a=" << a << ", fired=" << fireCounter
         << " times )" << endl;
    for (unsigned int r = 0; r < n_reactants; ++r) {
        cout << "      -" << this->reactantTemplates[r]->getMoleculeTypeName();
        cout << "\t(count=" << this->getReactantCount(r) << ")." << endl;
    }
}


void NFcore::pickOncePerComplex(ReactantList *rl, MappingSet *&ms, System *sys)
{
	// countDistinctComplexes() is cached on the topology and on the list, and
	// update_a() has just asked it, so a list whose matches each sit in a
	// complex of their own costs nothing more than pickRandom().
	if (countDistinctComplexes(rl, sys) < rl->size()) {
		static thread_local std::vector<MappingSet*> reps;
		collectReactantRepresentatives(rl, true, reps);
		if (!reps.empty()) {
			ms = reps[sys->getRNG().random_int(0, (int)reps.size())];
			return;
		}
	}
	rl->pickRandom(ms, sys->getRNG());
}

MappingSet *NFcore::pickFromTreeOncePerComplex(ReactantTree *tree, double value)
{
	// The same walk and the same terms as perComplexRateFactorSum().
	static thread_local std::unordered_set<int> seen;
	seen.clear();
	MappingSet *last = 0;
	double cum = 0.0;
	int size = tree->size();
	for (int i = 0; i < size; ++i) {
		MappingSet *ms = tree->getMappingSetByIndex(i);
		if (!ms || ms->getNumOfMappings() == 0) continue;
		Mapping *mapping = ms->get(0);
		if (!mapping || !mapping->getMolecule()) continue;
		if (!seen.insert(mapping->getMolecule()->getComplexID()).second) continue;
		last = ms;
		cum += tree->getRateFactor(i);
		if (value < cum) return ms;
	}
	return last;
}


BasicRxnClass::BasicRxnClass(string name, double baseRate, string baseRateName, TransformationSet *transformationSet, System *s) :
	ReactionClass(name,baseRate,baseRateName,transformationSet,s)
{
	this->reactionType = BASIC_RXN;  //set as normal reaction here, but deriving reaction classes can change this
	reactantLists = new ReactantList *[n_reactants];
	//Set up the reactantLists
	for(unsigned int r=0; r<n_reactants; r++)
		reactantLists[r]=(new ReactantList(r,transformationSet,25,this->system));
	
	this->connectivityFlag = s->getConnectivityFlag();
	this->ruleMonkeyFastHomodimer = (n_reactants == 2
		&& !reactantMayFork[0] && !reactantMayFork[1]
		&& reactantTemplates[0] != 0 && reactantTemplates[1] != 0
		&& reactantTemplates[0]->hasIdenticalSingleMoleculePattern(reactantTemplates[1]));
}


BasicRxnClass::~BasicRxnClass()
{
    //cout<<"  -------------------------------\n  ----------------------------\n";
	//cout<<"Reaction: "<<name<<endl;
	//this->reactantLists[0]->printDetails();

	//this->reactantLists[0]->removeMappingSet(0);
	//this->reactantLists[0]->removeMappingSet(3);
	//this->reactantLists[0]->removeMappingSet(6);
	//this->reactantLists[0]->removeMappingSet(9);

	//cout<<endl<<endl<<endl;
	//this->reactantLists[0]->printDetails();




	if(DEBUG) cout<<"Destroying rxn: "<<name<<endl;

	for(unsigned int r=0; r<n_reactants; r++)
	{
		//delete reactantTemplates[r]; DO NOT DELETE HERE (MoleculeType has responsibility of
		//deleting all template molecules of its type now.
		delete reactantLists[r];
	}
	delete [] reactantLists;
}

void BasicRxnClass::init()
{
	for(unsigned int r=0; r<n_reactants; r++)
	{
		reactantTemplates[r]->getMoleculeType()->addReactionClass(this,r);
	}
}


void BasicRxnClass::prepareForSimulation()
{

}


/**
 * Updates a molecule's reaction membership and a reaction's reactant list
 *
 * If a molecule matches the TemplateMolecule of a reaction, then it gets added.
 * Note that NFsim has a single arbitrary TemplateMolecule for each reactant
 * complex for a reaction. So it assumes that you will always check the molecule
 * that matches the designated TemplateMolecule of a reaction for updates. So if
 * I modify the identification of reactant molecules in
 * TransformationSet::getListOfProducts(), I need to make sure that every molecule
 * that is part of a reaction whose propensity might change is included in the
 * listOfProducts.
 *
 * This is the gateway function to TemplateMolecule::compare().
 * @author Arvind Rasi Subramaniam
 * @param m - molecule that is being compared against the TemplateMolecule of a reaction
 * @param reactantPos - the reactant number among the reaction's reacant complexes
 * (note that every connected complex gets only one reactant number.)
 * @return true if there are no errors.
 */
bool BasicRxnClass::tryToAdd(Molecule *m, unsigned int reactantPos)
{
	int rxnIndex = m->getMoleculeType()->getRxnIndex(this, reactantPos);
	return tryToAddWithIndex(m, reactantPos, rxnIndex);
}

bool BasicRxnClass::tryToAddWithIndex(Molecule *m, unsigned int reactantPos,
		int rxnIndex)
{
	if (system != 0 && system->isProfilingEnabled())
		system->recordProfileMatchCandidate();

	//First a bit of error checking, that you should skip unless we are debugging...
	//	if(reactantPos<0 || reactantPos>=n_reactants || m==NULL)
	//	{
	//		cout<<"Error adding molecule to reaction!!  Invalid molecule or reactant position given.  Quitting."<<endl;
	//		exit(1);
	//	}

	//Get the specified reactantList
	ReactantList *rl = reactantLists[reactantPos];

	// The caller may already know the MoleculeType-local registration index.
	// Avoid the legacy reaction/position lookup on hot sparse-membership paths.
	//cout<<" got mappingSetId: " << m->getRxnListMappingId(rxnIndex)<<" size: " <<rl->size()<<endl;
	//cout<< " testing whether to add molecule ";
	//m->printDetails();
	//cout<<" ... as a mormal reaction "<<this->name<<endl;


	//If this reaction has multiple instances, we always remove them all!
	// then we remap because other mappings may have changed.  Yes, this may
	// be more ineffecient, but it is the fast implementation
	if(rl->getHasClonedMappings()) {
		removeAllMatches(m,rxnIndex,rl);
	}

	// Cheap note for countDistinctComplexes(): while every matched molecule is a
	// singleton complex, no complex can hold two matches and the distinct-complex
	// count is just size().
	if (countsOncePerComplex(reactantPos) && m->getComplexID() >= 0 && m->getComplex() != 0) {
		rl->noteMappedComplexSize(m->getComplex()->getComplexSize());
	}

	//Try to map it, in every way the rule tells apart
	updateListMatches(m,reactantPos,rl,rxnIndex);

	return true;
}



void BasicRxnClass::remove(Molecule *m, unsigned int reactantPos)
{

	//First a bit of error checking...
	if(reactantPos<0 || reactantPos>=n_reactants || m==NULL)
	{
		cout<<"Error removing molecule from a reaction!!  Invalid molecule or reactant position given.  Quitting."<<endl;
		throw std::runtime_error("NFsim Reaction error at line 958");
	}


	//Get the specified reactantList
	ReactantList *rl = reactantLists[reactantPos];

	//Take out every match the molecule holds: it can hold more than one
	int rxnIndex = m->getMoleculeType()->getRxnIndex(this,reactantPos);
	removeAllMatches(m,rxnIndex,rl);
}




void BasicRxnClass::notifyRateFactorChange(Molecule* /*m*/, int /*reactantIndex*/, int /*rxnListIndex*/)
{
	cerr<<"You are trying to notify a Basic Reaction of a rate Factor Change!!! You should only use this"<<endl;
	cerr<<"function for DORrxnClass rules!  For this offense, I must abort now."<<endl;
	throw std::runtime_error("NFsim Reaction error at line 984");
}

namespace {

static const int kRuleMonkeyMaxNarySlots = 6;
static const int kRuleMonkeyMaxDistinctRetries = 64;

struct NaryPartitionRM {
	double mu;
	std::vector<unsigned int> blocks;
};

static int popcountMaskRM(unsigned int v) {
	int c = 0;
	for (; v != 0; v &= (v - 1)) ++c;
	return c;
}

static const std::vector<NaryPartitionRM>& getNaryPartitionsRM(int n) {
	static std::vector<NaryPartitionRM> cache[kRuleMonkeyMaxNarySlots + 1];
	if (!cache[n].empty()) return cache[n];

	std::vector<NaryPartitionRM> out;
	std::vector<int> blockOf(n, 0);
	std::function<void(int, int)> rec = [&](int idx, int nBlocks) {
		if (idx == n) {
			NaryPartitionRM p;
			p.blocks.assign(nBlocks, 0);
			for (int i = 0; i < n; ++i)
				p.blocks[blockOf[i]] |= (1u << i);
			p.mu = 1.0;
			for (size_t bi = 0; bi < p.blocks.size(); ++bi) {
				int sz = popcountMaskRM(p.blocks[bi]);
				double term = ((sz - 1) % 2 == 0) ? 1.0 : -1.0;
				for (int f = 2; f <= sz - 1; ++f) term *= f;
				p.mu *= term;
			}
			out.push_back(p);
			return;
		}
		for (int b = 0; b < nBlocks; ++b) {
			blockOf[idx] = b;
			rec(idx + 1, nBlocks);
		}
		blockOf[idx] = nBlocks;
		rec(idx + 1, nBlocks + 1);
	};
	rec(0, 0);
	cache[n] = out;
	return cache[n];
}

} // anonymous namespace

bool BasicRxnClass::isRuleMonkeySameComponents() const
{
	if (n_reactants != 2) return false;
	if (isPopulationType[0] || isPopulationType[1]) return false;
	if (contextCountsPerComplex[0] || contextCountsPerComplex[1]) return false;
	if (reactantTemplates[0]->getMoleculeType() != reactantTemplates[1]->getMoleculeType())
		return false;
	return transformationSet->hasSymBindingTransform()
	    || (transformationSet->usingSymmetryFactor()
	        && transformationSet->getSymmetryFactor() < 1.0);
}

double BasicRxnClass::ruleMonkeyCombinationCount() const
{
	if (n_reactants == 0) {
		return 1.0;
	}
	if (n_reactants == 1) {
		return (double)getCorrectedReactantCount(0);
	}
	if (n_reactants == 2) {
		// Match RuleMonkey 3.x (compute_propensity):
		//   - For same_components homodimers (A + A on the same component),
		//     analytically deflate self-molecule pairs: (N0 * N1 - sum_m c0(m)*c1(m)).
		//     (baseRate already carries the 0.5 symmetry factor.)
		//   - For all other bimolecular rules, use the product of reactant counts;
		//     same-molecule and same-complex pairs (under -cb/-bscb) are rejected
		//     at fire time as null events by TransformationSet::checkMolecularity().
		if (isRuleMonkeySameComponents()) {
			int size0 = reactantLists[0]->size();
			int size1 = reactantLists[1]->size();
			if (size0 == 0 || size1 == 0) return 0.0;

			// Fast O(1) path: only valid when both reactant templates are identical
			// single-molecule patterns with no symmetric or disjoint components,
			// guaranteeing each molecule has at most one mapping and both lists
			// contain the exact same set of molecules.
			if (ruleMonkeyFastHomodimer
			    && !reactantLists[0]->getHasClonedMappings()
			    && !reactantLists[1]->getHasClonedMappings()
			    && size0 == size1) {
				double n = (double)size0;
				return n * (n - 1.0);
			}

			// Multi-site homodimer (e.g., A(b,b) + A(b,b)): O(N) sum_m c0(m)*c1(m).
			static thread_local std::unordered_map<Molecule*, std::pair<int, int> > molCounts;
			molCounts.clear();
			for (int i = 0; i < size0; ++i) {
				MappingSet *ms = reactantLists[0]->getMappingSetByIndex(i);
				if (ms && ms->getNumOfMappings() > 0 && ms->get(0) && ms->get(0)->getMolecule()) {
					molCounts[ms->get(0)->getMolecule()].first++;
				}
			}
			for (int j = 0; j < size1; ++j) {
				MappingSet *ms = reactantLists[1]->getMappingSetByIndex(j);
				if (ms && ms->getNumOfMappings() > 0 && ms->get(0) && ms->get(0)->getMolecule()) {
					molCounts[ms->get(0)->getMolecule()].second++;
				}
			}
			double sameMolPairs = 0.0;
			for (auto it = molCounts.begin(); it != molCounts.end(); ++it) {
				sameMolPairs += (double)it->second.first * (double)it->second.second;
			}
			double valid = (double)size0 * (double)size1 - sameMolPairs;
			return (valid > 0.0) ? valid : 0.0;
		}
		return (double)getCorrectedReactantCount(0) * (double)getCorrectedReactantCount(1);
	}

	// N-ary (3 <= n_reactants <= 6) without population types:
	// Match RuleMonkey 3.x nary_distinct_sum using Mobius inversion on the
	// partition lattice over distinct seed molecules.
	bool hasPop = false;
	for (unsigned int i = 0; i < n_reactants; ++i) {
		if (isPopulationType[i]) { hasPop = true; break; }
	}
	if (!hasPop && (int)n_reactants <= kRuleMonkeyMaxNarySlots) {
		const int n = (int)n_reactants;
		static thread_local std::unordered_map<Molecule*, std::array<int, kRuleMonkeyMaxNarySlots> > slotCounts;
		static thread_local std::vector<MappingSet*> reps;
		slotCounts.clear();

		for (int s = 0; s < n; ++s) {
			collectReactantRepresentatives(reactantLists[s], contextCountsPerComplex[s], reps);
			if (reps.empty()) return 0.0;
			for (size_t i = 0; i < reps.size(); ++i) {
				MappingSet *ms = reps[i];
				if (ms && ms->getNumOfMappings() > 0 && ms->get(0) && ms->get(0)->getMolecule()) {
					Molecule *m = ms->get(0)->getMolecule();
					auto it = slotCounts.find(m);
					if (it == slotCounts.end()) {
						std::array<int, kRuleMonkeyMaxNarySlots> arr;
						arr.fill(0);
						arr[s] = 1;
						slotCounts.emplace(m, arr);
					} else {
						it->second[s]++;
					}
				}
			}
		}

		const unsigned int maskCount = (1u << n);
		double subsetTotals[1u << kRuleMonkeyMaxNarySlots];
		for (unsigned int mask = 0; mask < maskCount; ++mask) subsetTotals[mask] = 0.0;

		for (auto it = slotCounts.begin(); it != slotCounts.end(); ++it) {
			const auto &arr = it->second;
			for (unsigned int mask = 1; mask < maskCount; ++mask) {
				double prod = 1.0;
				for (int s = 0; s < n; ++s) {
					if (mask & (1u << s)) {
						if (arr[s] == 0) { prod = 0.0; break; }
						prod *= (double)arr[s];
					}
				}
				subsetTotals[mask] += prod;
			}
		}

		const std::vector<NaryPartitionRM>& partitions = getNaryPartitionsRM(n);
		double distinctTuples = 0.0;
		for (size_t pi = 0; pi < partitions.size(); ++pi) {
			double term = partitions[pi].mu;
			for (size_t bi = 0; bi < partitions[pi].blocks.size(); ++bi) {
				term *= subsetTotals[partitions[pi].blocks[bi]];
			}
			distinctTuples += term;
		}
		return (distinctTuples > 0.0) ? distinctTuples : 0.0;
	}

	double validCombinations = 1.0;
	for(unsigned int i=0; i<n_reactants; i++) {
		validCombinations *= (double)getCorrectedReactantCount(i);
	}
	return validCombinations;
}

namespace {
Compartment *speciesCompartmentOfMapping(MappingSet *ms)
{
	if (ms == nullptr || ms->getNumOfMappings() == 0) return nullptr;
	Mapping *m0 = ms->get(0);
	Molecule *mol = (m0 != nullptr) ? m0->getMolecule() : nullptr;
	if (mol == nullptr) return nullptr;
	Compartment *comp = mol->getCompartment();
	if (comp == nullptr) return nullptr;
	if (comp->getSpatialDimensions() == 2) return comp;
	if (comp->getSpatialDimensions() == 3 && mol->getDegree() > 0) {
		Complex *cx = (mol->getComplexID() >= 0) ? mol->getComplex() : nullptr;
		if (cx != nullptr && cx->isAlive()) {
			for (Molecule *cm : cx->complexMembers) {
				if (cm == nullptr || !cm->isAlive()) continue;
				Compartment *cc = cm->getCompartment();
				if (cc != nullptr && cc->getSpatialDimensions() == 2) return cc;
			}
		} else {
			list<Molecule *> members;
			mol->traverseBondedNeighborhood(members, ReactionClass::NO_LIMIT);
			for (Molecule *cm : members) {
				if (cm == nullptr || !cm->isAlive()) continue;
				Compartment *cc = cm->getCompartment();
				if (cc != nullptr && cc->getSpatialDimensions() == 2) return cc;
			}
		}
	}
	return comp;
}

double bimolecularPairVolumeDenom(Compartment *c0, Compartment *c1, double npqu)
{
	if (c0 == nullptr && c1 == nullptr) return 1.0;
	if (c0 == nullptr || c1 == nullptr) return 0.0;
	const int d0 = c0->getSpatialDimensions();
	const int d1 = c1->getSpatialDimensions();
	double vol = 0.0;
	if (d0 == 2 && d1 == 2) {
		if (c0 != c1) return 0.0;
		vol = c0->getSize();
	} else if (d0 == 2 && d1 == 3) {
		if (!c0->adjacent(c1)) return 0.0;
		vol = c1->getSize();
	} else if (d0 == 3 && d1 == 2) {
		if (!c1->adjacent(c0)) return 0.0;
		vol = c0->getSize();
	} else if (d0 == 3 && d1 == 3) {
		if (c0 != c1) return 0.0;
		vol = c0->getSize();
	} else {
		return 0.0;
	}
	if (npqu > 0.0) vol *= npqu;
	return (std::isfinite(vol) && vol > 0.0) ? vol : 0.0;
}
} // namespace

double BasicRxnClass::exactRuleMonkey_a()
{
	if(this->totalRateFlag) {
		double exact_a = baseRate;
		if (exact_a > 0.0) {
			if (n_reactants >= 2) {
				if (!hasValidMultiReactantTuple(
						transformationSet, reactantLists, n_reactants,
						isPopulationType, identicalPopCountCorrection)) {
					exact_a = 0.0;
				}
			} else {
				for(unsigned int i=0; i<n_reactants; i++)
					if(getCorrectedReactantCount(i)==0) exact_a = 0.0;
			}
		}
		return exact_a;
	}

	if (dynamicCompartmentVolumeScaling && n_reactants == 2) {
		const bool sameCompHomodimer = isRuleMonkeySameComponents();
		struct CompCount {
			Compartment *comp = nullptr;
			double weight = 0.0;
			std::unordered_map<Molecule *, int> molCounts;
		};
		std::vector<CompCount> counts0, counts1;
		auto accumulateSlot = [&](unsigned int slot, std::vector<CompCount> &counts) {
			ReactantList *rl = reactantLists[slot];
			const int sz = rl->size();
			for (int i = 0; i < sz; ++i) {
				MappingSet *ms = rl->getMappingSetByIndex(static_cast<unsigned int>(i));
				if (ms == nullptr || ms->getNumOfMappings() == 0) continue;
				Molecule *mol = (ms->get(0) != nullptr) ? ms->get(0)->getMolecule() : nullptr;
				Compartment *spComp = speciesCompartmentOfMapping(ms);
				const double weight = isPopulationType[slot]
					? static_cast<double>(mol != nullptr ? mol->getPopulation() : 0)
					: 1.0;
				CompCount *target = nullptr;
				for (auto &entry : counts) {
					if (entry.comp == spComp) {
						target = &entry;
						break;
					}
				}
				if (target == nullptr) {
					counts.push_back(CompCount{spComp, 0.0, {}});
					target = &counts.back();
				}
				target->weight += weight;
				if (sameCompHomodimer && mol != nullptr) {
					target->molCounts[mol] += 1;
				}
			}
		};
		accumulateSlot(0, counts0);
		accumulateSlot(1, counts1);
		const double npqu = (system != nullptr) ? system->getNumberPerQuantityUnit() : 0.0;
		double weightedPairs = 0.0;
		for (const auto &e0 : counts0) {
			for (const auto &e1 : counts1) {
				const double denom = bimolecularPairVolumeDenom(e0.comp, e1.comp, npqu);
				if (denom <= 0.0) continue;
				double pairs = e0.weight * e1.weight;
				if (sameCompHomodimer && e0.comp == e1.comp) {
					double sameMolPairs = 0.0;
					for (const auto &kv : e0.molCounts) {
						auto it = e1.molCounts.find(kv.first);
						if (it != e1.molCounts.end()) {
							sameMolPairs += static_cast<double>(kv.second) * static_cast<double>(it->second);
						}
					}
					pairs = std::max(0.0, pairs - sameMolPairs);
				}
				if (pairs > 0.0) {
					weightedPairs += pairs / denom;
				}
			}
		}
		return weightedPairs * baseRate * siblingComplexScaleFactor();
	}

	return ruleMonkeyCombinationCount() * baseRate * siblingComplexScaleFactor();
}

double BasicRxnClass::update_a()
{
	if (useRuleMonkey) {
		a = exactRuleMonkey_a();
		return a;
	}
	if (dynamicCompartmentVolumeScaling && n_reactants == 2 && !this->totalRateFlag) {
		std::vector<std::pair<Compartment *, double>> counts0, counts1;
		auto accumulateSlot = [&](unsigned int slot,
		                          std::vector<std::pair<Compartment *, double>> &counts) {
			ReactantList *rl = reactantLists[slot];
			const int sz = rl->size();
			for (int i = 0; i < sz; ++i) {
				MappingSet *ms = rl->getMappingSetByIndex(static_cast<unsigned int>(i));
				if (ms == nullptr || ms->getNumOfMappings() == 0) continue;
				Compartment *spComp = speciesCompartmentOfMapping(ms);
				const double weight = isPopulationType[slot]
					? static_cast<double>(ms->get(0)->getMolecule()->getPopulation())
					: 1.0;
				bool found = false;
				for (auto &entry : counts) {
					if (entry.first == spComp) {
						entry.second += weight;
						found = true;
						break;
					}
				}
				if (!found) counts.emplace_back(spComp, weight);
			}
		};
		accumulateSlot(0, counts0);
		accumulateSlot(1, counts1);
		const double npqu = (system != nullptr) ? system->getNumberPerQuantityUnit() : 0.0;
		double weightedPairs = 0.0;
		for (const auto &e0 : counts0) {
			for (const auto &e1 : counts1) {
				const double denom = bimolecularPairVolumeDenom(e0.first, e1.first, npqu);
				if (denom > 0.0) {
					weightedPairs += (e0.second * e1.second) / denom;
				}
			}
		}
		a = weightedPairs * baseRate * siblingComplexScaleFactor();
		return a;
	}
	// Use the total rate law convention (macroscopic rate)
	if(this->totalRateFlag) {
		a=baseRate;
		if (a > 0.0) {
			if (n_reactants >= 2) {
				if (!hasValidMultiReactantTuple(
						transformationSet, reactantLists, n_reactants,
						isPopulationType, identicalPopCountCorrection)) {
					a = 0.0;
				}
			} else {
				for(unsigned int i=0; i<n_reactants; i++)
					if(getCorrectedReactantCount(i)==0) a=0.0;
			}
		}

	// Use the standard microscopic rate
	} else {
		a = 1.0;
		for(unsigned int i=0; i<n_reactants; i++) {
			a*=getCorrectedReactantCount(i);
		}
		a*=baseRate;
		a*=siblingComplexScaleFactor();
	}
	return a;
}


int BasicRxnClass::getReactantCount(unsigned int reactantIndex) const
{
	return isPopulationType[reactantIndex] ?
			   reactantLists[reactantIndex]->getPopulation()
			 : reactantLists[reactantIndex]->size();
}


void BasicRxnClass::collectReactantComplexKeys(unsigned int reactantIndex, vector<int> &out) const
{
	ReactantList *rl = reactantLists[reactantIndex];
	const int sz = rl->size();
	if (requiresFilteredReactantCounts()) {
		const bool checkSingleMol = (n_reactants == 1 &&
			transformationSet->getComplexBookkeeping() &&
			(transformationSet->getProductsCannotForm() ||
			 transformationSet->hasProductSideChecks()));
		const bool checkSingleProduct = (n_reactants == 1 && (transformationSet->hasProductFilters() || transformationSet->hasMoveTransform()));
		if (transformationSet->hasReactantFilters() || checkSingleMol || checkSingleProduct) {
			for (int i = 0; i < sz; ++i) {
				MappingSet *ms = rl->getMappingSetByIndex(static_cast<unsigned int>(i));
				if (ms == nullptr || ms->getNumOfMappings() == 0) continue;
				Mapping *m0 = ms->get(0);
				if (m0 == nullptr || m0->getMolecule() == nullptr) continue;
				Molecule *mol = m0->getMolecule();
				if (!transformationSet->checkReactantFilters(static_cast<int>(reactantIndex), mol)) continue;
				if (checkSingleMol || checkSingleProduct) {
					MappingSet *single[1] = { ms };
					if (checkSingleMol && !transformationSet->checkMolecularity(single)) continue;
					if (checkSingleProduct && !transformationSet->checkProductFilters(single)) continue;
				}
				out.push_back(ReactionClass::complexIdentityKey(mol));
			}
			return;
		}
	}
	for (int i = 0; i < sz; ++i) {
		MappingSet *ms = rl->getMappingSetByIndex(static_cast<unsigned int>(i));
		if (ms == nullptr || ms->getNumOfMappings() == 0) continue;
		Mapping *m0 = ms->get(0);
		if (m0 == nullptr || m0->getMolecule() == nullptr) continue;
		out.push_back(ReactionClass::complexIdentityKey(m0->getMolecule()));
	}
}


int BasicRxnClass::getCorrectedReactantCount(unsigned int reactantIndex) const
{
	if (requiresFilteredReactantCounts()) {
		if (n_reactants > 1 && transformationSet->hasProductFilters()) {
			throw std::runtime_error(
				"NFsim cannot combine multi-reactant nonlinear or TotalRate rule '" +
				name + "' with product filters");
		}
		if (countsOncePerComplex(reactantIndex)) {
			if (reactantIndex < permutationSiblings.size() &&
					!permutationSiblings[reactantIndex].empty()) {
				return countUnionDistinctComplexes(reactantIndex);
			}
			return countSelfDistinctComplexes(reactantIndex);
		}
		const bool checkSingleMol = (n_reactants == 1 &&
			transformationSet->getComplexBookkeeping() &&
			(transformationSet->getProductsCannotForm() ||
			 transformationSet->hasProductSideChecks()));
		const bool checkSingleProduct = (n_reactants == 1 && (transformationSet->hasProductFilters() || transformationSet->hasMoveTransform()));
		if (!transformationSet->hasReactantFilters() && !checkSingleMol && !checkSingleProduct) {
			return isPopulationType[reactantIndex]
				? std::max(reactantLists[reactantIndex]->getPopulation() - identicalPopCountCorrection[reactantIndex], 0)
				: reactantLists[reactantIndex]->size();
		}
		ReactantList *rl = reactantLists[reactantIndex];
		const int sz = rl->size();
		int validCount = 0;
		for (int i = 0; i < sz; ++i) {
			MappingSet *ms = rl->getMappingSetByIndex(static_cast<unsigned int>(i));
			if (ms == nullptr || ms->getNumOfMappings() == 0) continue;
			Mapping *m0 = ms->get(0);
			if (m0 == nullptr || m0->getMolecule() == nullptr) continue;
			Molecule *mol = m0->getMolecule();
			if (!transformationSet->checkReactantFilters(static_cast<int>(reactantIndex), mol)) continue;
			if (checkSingleMol || checkSingleProduct) {
				MappingSet *single[1] = { ms };
				if (checkSingleMol && !transformationSet->checkMolecularity(single)) continue;
				if (checkSingleProduct && !transformationSet->checkProductFilters(single)) continue;
			}
			validCount += isPopulationType[reactantIndex] ? mol->getPopulation() : 1;
		}
		if (isPopulationType[reactantIndex]) {
			return std::max(validCount - identicalPopCountCorrection[reactantIndex], 0);
		}
		return validCount;
	}

	// contextCountsPerComplex counts a reactant the rule never transforms once
	// per complex, and nonlinear Sat/Hill rate laws count MatchOnce / whole-species
	// deletion reactants once per complex without thinning in fire().
	if (countsOncePerComplex(reactantIndex)) {
		if (nonlinearCountsOncePerComplex(reactantIndex) &&
				reactantIndex < permutationSiblings.size() &&
				!permutationSiblings[reactantIndex].empty()) {
			return countUnionDistinctComplexes(reactantIndex);
		}
		return countDistinctComplexes(reactantLists[reactantIndex], system);
	}

	return isPopulationType[reactantIndex] ?
			   std::max( reactantLists[reactantIndex]->getPopulation()
			             - identicalPopCountCorrection[reactantIndex], 0 )
			 : reactantLists[reactantIndex]->size();
}

void BasicRxnClass::printFullDetails() const
{
	cout<<"BasicRxnClass: "<<name<<endl;
	for(unsigned int i=0; i<n_reactants; i++)
		reactantLists[i]->printDetails();
}


void BasicRxnClass::pickRuleMonkeyMappingSets(double /*random_A_number*/) const
{
	NfsimRNG& rng = system->getMappingRNG();
	if (dynamicCompartmentVolumeScaling && n_reactants == 2 && !this->totalRateFlag) {
		const bool sameCompHomodimer = isRuleMonkeySameComponents();
		struct SlotBucket {
			Compartment *comp = nullptr;
			std::vector<MappingSet *> items;
			double totalWeight = 0.0;
			std::unordered_map<Molecule *, int> molCounts;
		};
		std::vector<SlotBucket> buckets0, buckets1;
		auto collectSlot = [&](unsigned int slot, std::vector<SlotBucket> &buckets) {
			ReactantList *rl = reactantLists[slot];
			const int sz = rl->size();
			for (int i = 0; i < sz; ++i) {
				MappingSet *ms = rl->getMappingSetByIndex(static_cast<unsigned int>(i));
				if (ms == nullptr || ms->getNumOfMappings() == 0) continue;
				Molecule *mol = (ms->get(0) != nullptr) ? ms->get(0)->getMolecule() : nullptr;
				Compartment *spComp = speciesCompartmentOfMapping(ms);
				const double weight = isPopulationType[slot]
					? static_cast<double>(mol != nullptr ? mol->getPopulation() : 0)
					: 1.0;
				SlotBucket *target = nullptr;
				for (auto &b : buckets) {
					if (b.comp == spComp) { target = &b; break; }
				}
				if (target == nullptr) {
					buckets.push_back(SlotBucket{spComp, {}, 0.0, {}});
					target = &buckets.back();
				}
				target->items.push_back(ms);
				target->totalWeight += weight;
				if (sameCompHomodimer && mol != nullptr) {
					target->molCounts[mol] += 1;
				}
			}
		};
		collectSlot(0, buckets0);
		collectSlot(1, buckets1);
		const double npqu = (system != nullptr) ? system->getNumberPerQuantityUnit() : 0.0;
		struct CompPair {
			std::size_t idx0;
			std::size_t idx1;
			double weight;
		};
		std::vector<CompPair> pairs;
		double totalWeight = 0.0;
		for (std::size_t i = 0; i < buckets0.size(); ++i) {
			for (std::size_t j = 0; j < buckets1.size(); ++j) {
				const double denom = bimolecularPairVolumeDenom(
					buckets0[i].comp, buckets1[j].comp, npqu);
				if (denom <= 0.0) continue;
				double validPairs = buckets0[i].totalWeight * buckets1[j].totalWeight;
				if (sameCompHomodimer && buckets0[i].comp == buckets1[j].comp) {
					double sameMolPairs = 0.0;
					for (const auto &kv : buckets0[i].molCounts) {
						auto it = buckets1[j].molCounts.find(kv.first);
						if (it != buckets1[j].molCounts.end()) {
							sameMolPairs += static_cast<double>(kv.second) * static_cast<double>(it->second);
						}
					}
					validPairs = std::max(0.0, validPairs - sameMolPairs);
				}
				const double w = validPairs / denom;
				if (w > 0.0) {
					pairs.push_back(CompPair{i, j, w});
					totalWeight += w;
				}
			}
		}
		if (pairs.empty() || totalWeight <= 0.0) {
			mappingSet[0] = nullptr;
			mappingSet[1] = nullptr;
			return;
		}
		const CompPair *chosen = &pairs.back();
		if (pairs.size() > 1) {
			const double target = rng.random(totalWeight);
			double acc = 0.0;
			for (const auto &p : pairs) {
				acc += p.weight;
				if (target <= acc) {
					chosen = &p;
					break;
				}
			}
		}
		auto pickFromBucket = [&](unsigned int slot, const SlotBucket &bucket) -> MappingSet * {
			if (bucket.items.empty()) return nullptr;
			if (isPopulationType[slot] && bucket.totalWeight > 0.0) {
				const double target = rng.random(bucket.totalWeight);
				double acc = 0.0;
				MappingSet *sel = bucket.items.back();
				for (MappingSet *cand : bucket.items) {
					Molecule *mol = (cand->get(0) != nullptr) ? cand->get(0)->getMolecule() : nullptr;
					acc += static_cast<double>(mol != nullptr ? mol->getPopulation() : 0);
					if (target <= acc) {
						sel = cand;
						break;
					}
				}
				return sel;
			}
			return bucket.items[static_cast<std::size_t>(rng.random_int(0, bucket.items.size()))];
		};
		const auto &b0 = buckets0[chosen->idx0];
		const auto &b1 = buckets1[chosen->idx1];
		if (sameCompHomodimer && b0.comp == b1.comp) {
			for (int retry = 0; retry < kRuleMonkeyMaxDistinctRetries; ++retry) {
				mappingSet[0] = pickFromBucket(0, b0);
				mappingSet[1] = pickFromBucket(1, b1);
				Molecule *m0 = (mappingSet[0] && mappingSet[0]->getNumOfMappings() > 0 && mappingSet[0]->get(0))
				                   ? mappingSet[0]->get(0)->getMolecule() : 0;
				Molecule *m1 = (mappingSet[1] && mappingSet[1]->getNumOfMappings() > 0 && mappingSet[1]->get(0))
				                   ? mappingSet[1]->get(0)->getMolecule() : 0;
				if (m0 != 0 && m1 != 0 && m0 != m1) return;
			}
			return;
		}
		mappingSet[0] = pickFromBucket(0, b0);
		mappingSet[1] = pickFromBucket(1, b1);
		return;
	}

	auto pickSlot = [&](unsigned int i) {
		if (isPopulationType[i]) {
			reactantLists[i]->pickRandomFromPopulation(mappingSet[i], rng);
		} else if (nonlinearCountsOncePerComplex(i)) {
			pickRandomPerComplex(reactantLists[i], mappingSet[i], rng);
		} else if (contextCountsPerComplex[i] && reactantLists[i]->mayShareComplexes()) {
			static thread_local std::vector<MappingSet*> reps;
			collectReactantRepresentatives(reactantLists[i], true, reps);
			if (!reps.empty()) {
				int idx = rng.random_int(0, (int)reps.size());
				mappingSet[i] = reps[idx];
			} else {
				reactantLists[i]->pickRandom(mappingSet[i], rng);
			}
		} else {
			reactantLists[i]->pickRandom(mappingSet[i], rng);
		}
	};

	if (!totalRateFlag && n_reactants == 2 && isRuleMonkeySameComponents()) {
		// Match RuleMonkey 3.x select_reactants (same_components path):
		// propensity deflated same-molecule pairs analytically, so retry until
		// two distinct seed molecules are drawn (up to kRuleMonkeyMaxDistinctRetries).
		for (int retry = 0; retry < kRuleMonkeyMaxDistinctRetries; ++retry) {
			pickSlot(0);
			pickSlot(1);
			Molecule *m0 = (mappingSet[0] && mappingSet[0]->getNumOfMappings() > 0 && mappingSet[0]->get(0))
			                   ? mappingSet[0]->get(0)->getMolecule() : 0;
			Molecule *m1 = (mappingSet[1] && mappingSet[1]->getNumOfMappings() > 0 && mappingSet[1]->get(0))
			                   ? mappingSet[1]->get(0)->getMolecule() : 0;
			if (m0 != 0 && m1 != 0 && m0 != m1) return;
		}
		return;
	}

	if (!totalRateFlag && n_reactants >= 3 && (int)n_reactants <= kRuleMonkeyMaxNarySlots) {
		bool hasPop = false;
		for (unsigned int i = 0; i < n_reactants; ++i) {
			if (isPopulationType[i]) { hasPop = true; break; }
		}
		if (!hasPop) {
			for (int retry = 0; retry < kRuleMonkeyMaxDistinctRetries; ++retry) {
				bool allDistinct = true;
				for (unsigned int i = 0; i < n_reactants; ++i) {
					pickSlot(i);
					Molecule *mi = (mappingSet[i] && mappingSet[i]->getNumOfMappings() > 0 && mappingSet[i]->get(0))
					                   ? mappingSet[i]->get(0)->getMolecule() : 0;
					if (mi == 0) { allDistinct = false; break; }
					for (unsigned int j = 0; j < i; ++j) {
						Molecule *mj = mappingSet[j]->get(0)->getMolecule();
						if (mi == mj) { allDistinct = false; break; }
					}
					if (!allDistinct) break;
				}
				if (allDistinct) return;
			}
			return;
		}
	}

	for (unsigned int i = 0; i < n_reactants; ++i) {
		pickSlot(i);
	}
}


void BasicRxnClass::pickMappingSets(double random_A_number) const
{
	if (useRuleMonkey) {
		pickRuleMonkeyMappingSets(random_A_number);
		return;
	}

    NfsimRNG& rng = system->getMappingRNG();
	if (dynamicCompartmentVolumeScaling && n_reactants == 2 && !this->totalRateFlag) {
		struct SlotBucket {
			Compartment *comp = nullptr;
			std::vector<MappingSet *> items;
		};
		std::vector<SlotBucket> buckets0, buckets1;
		auto collectSlot = [&](unsigned int slot, std::vector<SlotBucket> &buckets) {
			ReactantList *rl = reactantLists[slot];
			const int sz = rl->size();
			for (int i = 0; i < sz; ++i) {
				MappingSet *ms = rl->getMappingSetByIndex(static_cast<unsigned int>(i));
				if (ms == nullptr || ms->getNumOfMappings() == 0) continue;
				Compartment *spComp = speciesCompartmentOfMapping(ms);
				SlotBucket *target = nullptr;
				for (auto &b : buckets) {
					if (b.comp == spComp) { target = &b; break; }
				}
				if (target == nullptr) {
					buckets.push_back(SlotBucket{spComp, {}});
					target = &buckets.back();
				}
				target->items.push_back(ms);
			}
		};
		collectSlot(0, buckets0);
		collectSlot(1, buckets1);
		const double npqu = (system != nullptr) ? system->getNumberPerQuantityUnit() : 0.0;
		struct CompPair {
			std::size_t idx0;
			std::size_t idx1;
			double weight;
		};
		std::vector<CompPair> pairs;
		double totalWeight = 0.0;
		for (std::size_t i = 0; i < buckets0.size(); ++i) {
			for (std::size_t j = 0; j < buckets1.size(); ++j) {
				const double denom = bimolecularPairVolumeDenom(
					buckets0[i].comp, buckets1[j].comp, npqu);
				if (denom > 0.0) {
					const double w =
						(static_cast<double>(buckets0[i].items.size()) *
						 static_cast<double>(buckets1[j].items.size())) / denom;
					if (w > 0.0) {
						pairs.push_back(CompPair{i, j, w});
						totalWeight += w;
					}
				}
			}
		}
		if (pairs.empty() || totalWeight <= 0.0) {
			mappingSet[0] = nullptr;
			mappingSet[1] = nullptr;
			return;
		}
		// A sole compatible pair needs no draw before selecting its mappings.
		const CompPair *chosen = &pairs.back();
		if (pairs.size() > 1) {
			const double target = rng.random(totalWeight);
			double acc = 0.0;
			for (const auto &p : pairs) {
				acc += p.weight;
				if (target <= acc) {
					chosen = &p;
					break;
				}
			}
		}
		const auto &b0 = buckets0[chosen->idx0].items;
		const auto &b1 = buckets1[chosen->idx1].items;
		mappingSet[0] = b0[static_cast<std::size_t>(rng.random_int(0, b0.size()))];
		mappingSet[1] = b1[static_cast<std::size_t>(rng.random_int(0, b1.size()))];
		return;
	}
	if (requiresFilteredReactantCounts()) {
		const bool checkSingleMol = (n_reactants == 1 &&
			transformationSet->getComplexBookkeeping() &&
			(transformationSet->getProductsCannotForm() ||
			 transformationSet->hasProductSideChecks()));
		const bool checkSingleProduct = (n_reactants == 1 && (transformationSet->hasProductFilters() || transformationSet->hasMoveTransform()));
		const bool checkMultiProd = transformationSet->hasProductFilters() || transformationSet->hasMoveTransform();
		constexpr int kMaxRejectionAttempts = 64;

		// O(1) direct rejection sampling when multi-reactant lists have no
		// per-slot reactant filters; avoids O(N) full-list materialization.
		if (n_reactants >= 2 && !transformationSet->hasReactantFilters()) {
			bool anyEmpty = false;
			for (unsigned int i = 0; i < n_reactants; ++i) {
				if (reactantLists[i] == nullptr || reactantLists[i]->size() <= 0) {
					anyEmpty = true;
					break;
				}
			}
			if (anyEmpty) {
				for (unsigned int j = 0; j < n_reactants; ++j) mappingSet[j] = nullptr;
				return;
			}
			for (int attempt = 0; attempt < kMaxRejectionAttempts; ++attempt) {
				for (unsigned int i = 0; i < n_reactants; ++i) {
					if (isPopulationType[i]) {
						reactantLists[i]->pickRandomFromPopulation(mappingSet[i], rng);
					} else if (countsOncePerComplex(i)) {
						pickRandomPerComplex(reactantLists[i], mappingSet[i], rng);
					} else {
						reactantLists[i]->pickRandom(mappingSet[i], rng);
					}
				}
				if (transformationSet->checkMolecularity(mappingSet) &&
				    (!checkMultiProd || transformationSet->checkProductFilters(mappingSet))) {
					return;
				}
			}
		}

		vector<vector<MappingSet *>> validPerSlot(n_reactants);
		vector<int> totalPopPerSlot(n_reactants, 0);
		for (unsigned int i = 0; i < n_reactants; ++i) {
			ReactantList *rl = reactantLists[i];
			const int sz = rl->size();
			auto &valid = validPerSlot[i];
			int totalPop = 0;
			for (int k = 0; k < sz; ++k) {
				MappingSet *ms = rl->getMappingSetByIndex(static_cast<unsigned int>(k));
				if (ms == nullptr || ms->getNumOfMappings() == 0) continue;
				Mapping *m0 = ms->get(0);
				if (m0 == nullptr || m0->getMolecule() == nullptr) continue;
				Molecule *mol = m0->getMolecule();
				if (!transformationSet->checkReactantFilters(static_cast<int>(i), mol)) continue;
				if (checkSingleMol || checkSingleProduct) {
					MappingSet *single[1] = { ms };
					if (checkSingleMol && !transformationSet->checkMolecularity(single)) continue;
					if (checkSingleProduct && !transformationSet->checkProductFilters(single)) continue;
				}
				valid.push_back(ms);
				if (isPopulationType[i]) totalPop += mol->getPopulation();
			}
			totalPopPerSlot[i] = totalPop;
		}
		auto sampleSlot = [&](unsigned int i) -> MappingSet * {
			const auto &valid = validPerSlot[i];
			if (valid.empty()) return nullptr;
			if (isPopulationType[i] && totalPopPerSlot[i] > 0) {
				int target = rng.random_int(0, totalPopPerSlot[i]);
				int acc = 0;
				MappingSet *chosen = valid.back();
				for (MappingSet *cand : valid) {
					acc += cand->get(0)->getMolecule()->getPopulation();
					if (target < acc) {
						chosen = cand;
						break;
					}
				}
				return chosen;
			}
			if (countsOncePerComplex(i)) {
				complexMatchScratch.clear();
				complexMatchScratch.reserve(valid.size());
				for (MappingSet *cand : valid) {
					complexMatchScratch.emplace_back(
						ReactionClass::complexIdentityKey(cand->get(0)->getMolecule()), cand);
				}
				return selectGroupUniformly(complexMatchScratch, rng);
			}
			return valid[static_cast<size_t>(rng.random_int(0, static_cast<int>(valid.size())))];
		};

		if (n_reactants <= 1) {
			for (unsigned int i = 0; i < n_reactants; ++i) {
				mappingSet[i] = sampleSlot(i);
			}
			return;
		}

		for (unsigned int i = 0; i < n_reactants; ++i) {
			if (validPerSlot[i].empty()) {
				for (unsigned int j = 0; j < n_reactants; ++j) mappingSet[j] = nullptr;
				return;
			}
		}
		for (int attempt = 0; attempt < kMaxRejectionAttempts; ++attempt) {
			for (unsigned int i = 0; i < n_reactants; ++i) {
				mappingSet[i] = sampleSlot(i);
			}
			if (transformationSet->checkMolecularity(mappingSet) &&
			    (!checkMultiProd || transformationSet->checkProductFilters(mappingSet))) {
				return;
			}
		}
		// Exact fallback when rejection sampling did not hit a valid combination.
		if (n_reactants == 2) {
			vector<MappingSet *> reps0, reps1;
			collectFilteredReactantList(transformationSet, reactantLists[0], 0, countsOncePerComplex(0), reps0);
			collectFilteredReactantList(transformationSet, reactantLists[1], 1, countsOncePerComplex(1), reps1);
			vector<pair<int, int>> validPairs;
			MappingSet *pairBuf[2];
			for (int i = 0; i < static_cast<int>(reps0.size()); ++i) {
				pairBuf[0] = reps0[static_cast<size_t>(i)];
				for (int j = 0; j < static_cast<int>(reps1.size()); ++j) {
					pairBuf[1] = reps1[static_cast<size_t>(j)];
					if (transformationSet->checkMolecularity(pairBuf) &&
					    (!checkMultiProd || transformationSet->checkProductFilters(pairBuf))) {
						validPairs.emplace_back(i, j);
					}
				}
			}
			if (!validPairs.empty()) {
				const int sel = rng.random_int(0, static_cast<int>(validPairs.size()));
				mappingSet[0] = reps0[static_cast<size_t>(validPairs[static_cast<size_t>(sel)].first)];
				mappingSet[1] = reps1[static_cast<size_t>(validPairs[static_cast<size_t>(sel)].second)];
			}
			return;
		}
		vector<MappingSet *> tuple(n_reactants, nullptr);
		std::function<bool(unsigned int)> findValid = [&](unsigned int r) -> bool {
			if (r == n_reactants) {
				if (!transformationSet->checkMolecularity(tuple.data())) return false;
				if (checkMultiProd && !transformationSet->checkProductFilters(tuple.data())) return false;
				for (unsigned int i = 0; i < n_reactants; ++i) mappingSet[i] = tuple[i];
				return true;
			}
			for (MappingSet *ms : validPerSlot[r]) {
				tuple[r] = ms;
				if (findValid(r + 1)) return true;
			}
			return false;
		};
		findValid(0);
		return;
	}

	for(unsigned int i=0; i<n_reactants; i++)
	{
		if ( isPopulationType[i] ) {
			reactantLists[i]->pickRandomFromPopulation(mappingSet[i], rng);
		} else if (nonlinearCountsOncePerComplex(i)) {
			pickRandomPerComplex(reactantLists[i], mappingSet[i], rng);
		} else if (contextCountsPerComplex[i]) {
			// bngsim: once per complex, as getCorrectedReactantCount() counts it
			pickOncePerComplex(reactantLists[i], mappingSet[i], system);
		} else {
			reactantLists[i]->pickRandom(mappingSet[i], rng);
		}
	}
}

/*! Report the reaction-center molecule of every current match.  A rule that
 *  collapses many physically distinct transitions into one channel still holds
 *  one match per transition, so this is what allows q(s->s') to be compared
 *  per successor state rather than only aggregated by channel. */
void BasicRxnClass::listMatchIds(vector <int> &ids) const
{
	if (reactantLists == 0 || reactantLists[0] == 0) return;
	int n = reactantLists[0]->size();
	for (int i = 0; i < n; ++i) {
		MappingSet *ms = reactantLists[0]->getMappingSetByIndex((unsigned int) i);
		if (ms == 0 || ms->getNumOfMappings() == 0) continue;
		/* -1 separates one match from the next.  Every mapped molecule is
		 * reported, not just mapping 0, because the mapping order is not a
		 * stable function of position: the harness identifies the mover as the
		 * 5'-most molecule of the match instead of trusting that order. */
		if (i > 0) ids.push_back(-1);
		for (unsigned int k = 0; k < ms->getNumOfMappings(); ++k) {
			Mapping *m = ms->get(k);
			if (m == 0 || m->getMolecule() == 0) continue;
			ids.push_back(m->getMolecule()->getUniqueID());
		}
	}
}
