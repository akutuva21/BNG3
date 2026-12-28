#include <algorithm>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include "observable.hh"
#include "compartment.hh"
#include "../NFfunction/NFfunction.hh"


using namespace std;
using namespace NFcore;

namespace {

Compartment *complexSpeciesCompartment(const list<Molecule *> &members)
{
	Compartment *first = nullptr;
	for (Molecule *mol : members) {
		if (mol == nullptr || !mol->isAlive()) continue;
		Compartment *c = mol->getCompartment();
		if (c == nullptr) continue;
		if (c->getSpatialDimensions() == 2) return c;
		if (first == nullptr) first = c;
	}
	return first;
}

bool matchesNodeLocalConstraints(
	TemplateMolecule *tm,
	const TemplateMolecule::RootLocalConstraints &lc,
	Molecule *mol)
{
	if (tm == nullptr || mol == nullptr || !mol->isAlive()) return false;
	if (mol->getMoleculeType() != tm->getMoleculeType()) return false;
	if (!lc.compartment.empty()) {
		Compartment *c = mol->getCompartment();
		if (c == nullptr || c->getId() != lc.compartment) return false;
	}
	for (int compIdx : lc.empty) {
		if (mol->isBindingSiteBonded(compIdx)) return false;
	}
	for (int compIdx : lc.occupied) {
		if (!mol->isBindingSiteBonded(compIdx)) return false;
	}
	for (const auto &st : lc.states) {
		if (mol->getComponentState(st.first) != st.second) return false;
	}
	for (const auto &ex : lc.exclusions) {
		if (mol->getComponentState(ex.first) == ex.second) return false;
	}
	if (!lc.symmetric.empty()) {
		MoleculeType *mt = mol->getMoleculeType();
		vector<int> usedSites;
		usedSites.reserve(lc.symmetric.size());
		std::function<bool(size_t)> matchSym = [&](size_t idx) -> bool {
			if (idx == lc.symmetric.size()) return true;
			const auto &sym = lc.symmetric[idx];
			int *eqComps = nullptr;
			int nEq = 0;
			mt->getEquivalencyClass(eqComps, nEq, sym.component_name);
			for (int i = 0; i < nEq; ++i) {
				const int cIdx = eqComps[i];
				if (std::find(usedSites.begin(), usedSites.end(), cIdx) != usedSites.end()) continue;
				if (sym.bond_state == TemplateMolecule::EMPTY && mol->isBindingSiteBonded(cIdx)) continue;
				if (sym.bond_state == TemplateMolecule::OCCUPIED && !mol->isBindingSiteBonded(cIdx)) continue;
				if (sym.state_constraint != TemplateMolecule::NO_CONSTRAINT &&
				    mol->getComponentState(cIdx) != sym.state_constraint) continue;
				usedSites.push_back(cIdx);
				if (matchSym(idx + 1)) return true;
				usedSites.pop_back();
			}
			return false;
		};
		if (!matchSym(0)) return false;
	}
	return true;
}

int countTemplateMatchesRootedAt(
	TemplateMolecule *rootTm,
	Molecule *rootMol,
	const list<Molecule *> *knownComplexMembers = nullptr)
{
	if (rootTm == nullptr || rootMol == nullptr || !rootMol->isAlive()) return 0;
	if (rootMol->getMoleculeType() != rootTm->getMoleculeType()) return 0;

	// Fast path for single-molecule or strictly bonded templates with no connectedTo edges.
	auto matchSingleBoolean = [&]() -> int {
		bool usedCompiledSimple = false;
		bool matched = rootTm->matchesCompiledSimple(rootMol, usedCompiledSimple);
		if (!usedCompiledSimple) matched = rootTm->compare(rootMol);
		return matched ? 1 : 0;
	};
	if (rootTm->getN_connectedTo() == 0 &&
	    rootTm->getBondConstraintCount() == 0 &&
	    rootTm->getN_symCompBonds() == 0) {
		return matchSingleBoolean();
	}

	vector<TemplateMolecule *> allTms;
	TemplateMolecule::traverse(rootTm, allTms, TemplateMolecule::FIND_ALL);
	bool anyConnectedTo = false;
	for (TemplateMolecule *tm : allTms) {
		if (tm != nullptr && tm->getN_connectedTo() > 0) {
			anyConnectedTo = true;
			break;
		}
	}
	if (!anyConnectedTo) {
		return matchSingleBoolean();
	}

	struct BondedComponent {
		vector<TemplateMolecule *> tms;
		vector<TemplateMolecule::RootLocalConstraints> lcs;
		unordered_map<TemplateMolecule *, size_t> indexOf;
	};
	vector<BondedComponent> components;
	unordered_set<TemplateMolecule *> visitedTms;
	auto addComponentFrom = [&](TemplateMolecule *seed) -> bool {
		BondedComponent comp;
		TemplateMolecule::traverse(seed, comp.tms, TemplateMolecule::SKIP_CONNECTED_TO);
		comp.lcs.resize(comp.tms.size());
		for (size_t i = 0; i < comp.tms.size(); ++i) {
			TemplateMolecule *tm = comp.tms[i];
			visitedTms.insert(tm);
			comp.indexOf[tm] = i;
			if (!tm->collectRootLocalConstraints(comp.lcs[i])) return false;
			for (const auto &sym : comp.lcs[i].symmetric) {
				if (sym.partner != nullptr) return false;
			}
		}
		components.push_back(std::move(comp));
		return true;
	};
	if (!addComponentFrom(rootTm)) return matchSingleBoolean();
	for (TemplateMolecule *tm : allTms) {
		if (tm == nullptr || visitedTms.count(tm) != 0) continue;
		if (!addComponentFrom(tm)) return matchSingleBoolean();
	}
	if (components.size() <= 1) return matchSingleBoolean();

	auto matchComponent = [&](const BondedComponent &comp,
	                          Molecule *startMol,
	                          const unordered_set<Molecule *> &globallyUsed,
	                          vector<Molecule *> &assigned) -> bool {
		assigned.assign(comp.tms.size(), nullptr);
		if (startMol == nullptr || !startMol->isAlive() || globallyUsed.count(startMol) != 0) {
			return false;
		}
		if (!matchesNodeLocalConstraints(comp.tms[0], comp.lcs[0], startMol)) return false;
		assigned[0] = startMol;
		if (comp.tms.size() == 1 && comp.lcs[0].bonds.empty()) return true;

		unordered_set<Molecule *> localUsed;
		localUsed.insert(startMol);
		vector<size_t> queue{0};
		for (size_t head = 0; head < queue.size(); ++head) {
			const size_t u = queue[head];
			Molecule *mu = assigned[u];
			for (const auto &bond : comp.lcs[u].bonds) {
				if (!mu->isBindingSiteBonded(bond.component)) return false;
				Molecule *mv = mu->getBondedMolecule(bond.component);
				const int partnerSite = mu->getBondedMoleculeBindingSiteIndex(bond.component);
				if (mv == nullptr || !mv->isAlive()) return false;
				if (!bond.partner_component_symmetric && bond.partner_component >= 0 &&
				    partnerSite != bond.partner_component) {
					return false;
				}
				if (bond.partner_component_symmetric && !bond.partner_component_name.empty()) {
					int *eqComps = nullptr;
					int nEq = 0;
					mv->getMoleculeType()->getEquivalencyClass(eqComps, nEq, bond.partner_component_name);
					bool inClass = false;
					for (int ei = 0; ei < nEq; ++ei) {
						if (eqComps[ei] == partnerSite) { inClass = true; break; }
					}
					if (!inClass) return false;
				}
				auto vit = comp.indexOf.find(bond.partner);
				if (vit == comp.indexOf.end()) return false;
				const size_t v = vit->second;
				if (assigned[v] != nullptr) {
					if (assigned[v] != mv) return false;
				} else {
					if (globallyUsed.count(mv) != 0 || localUsed.count(mv) != 0) return false;
					if (!matchesNodeLocalConstraints(comp.tms[v], comp.lcs[v], mv)) return false;
					assigned[v] = mv;
					localUsed.insert(mv);
					queue.push_back(v);
				}
			}
		}
		return true;
	};

	unordered_set<Molecule *> used;
	vector<Molecule *> assigned0;
	if (!matchComponent(components[0], rootMol, used, assigned0)) return 0;
	for (Molecule *m : assigned0) used.insert(m);

	list<Molecule *> localComplexMols;
	const list<Molecule *> *complexMolsPtr = knownComplexMembers;
	if (complexMolsPtr == nullptr) {
		System *sys = rootMol->getMoleculeType()->getSystem();
		if (sys != nullptr && sys->isUsingComplex() && rootMol->getComplex() != nullptr) {
			complexMolsPtr = &(rootMol->getComplex()->complexMembers);
		} else {
			rootMol->traverseBondedNeighborhood(localComplexMols, ReactionClass::NO_LIMIT);
			complexMolsPtr = &localComplexMols;
		}
	}

	int totalEmbeddings = 0;
	std::function<void(size_t)> dfs = [&](size_t compIdx) {
		if (compIdx == components.size()) {
			++totalEmbeddings;
			return;
		}
		const auto &comp = components[compIdx];
		MoleculeType *targetType = comp.tms[0]->getMoleculeType();
		vector<Molecule *> assigned;
		for (Molecule *cand : *complexMolsPtr) {
			if (cand == nullptr || !cand->isAlive() || used.count(cand) != 0) continue;
			if (cand->getMoleculeType() != targetType) continue;
			if (!matchComponent(comp, cand, used, assigned)) continue;
			for (Molecule *m : assigned) used.insert(m);
			dfs(compIdx + 1);
			for (Molecule *m : assigned) used.erase(m);
		}
	};
	dfs(1);
	return totalEmbeddings;
}

} // namespace





Observable::Observable(string name)
{
	this->obsName = name;
	this->n_templates= 0;
	this->templateMolecules = 0;
	this->n_dependentRxns=0;
	this->dependentRxns= new ReactionClass *[n_dependentRxns];
	this->count=0;
	this->type=Observable::NO_TYPE;
	this->system=0;
	this->readByLocalFunction=false;
}

Observable::~Observable()
{
	delete [] dependentRxns;
	delete [] templateMolecules;

	this->n_templates = 0;
	this->templateMolecules = 0;
	this->n_dependentRxns = 0;
	this->dependentRxns = 0;
}

void Observable::notifyLocalFunctions()
{
	if (system) system->markGlobalLocalFunctionsDirty();
	for (LocalFunction *localFunction : localFunctionReferences) {
		if (localFunction != nullptr) localFunction->refreshObservableCounter();
	}
}

void Observable::clear()
{
	count = 0;
	notifyLocalFunctions();
}

void Observable::add()
{
	//First, we add to our observable count
	count++;

	updateDependentReactions();
	notifyLocalFunctions();
}

/* add multiple new matches to an observable (rather than call 'add' a bunch of times --justin */
/* useful for counters! */
void Observable::add( int n_matches )
{
	//debug
	//cout << "Observable::add( " << n_matches << " )" << endl;

	// First, we add to our observable count
	count += n_matches;

	updateDependentReactions();
	notifyLocalFunctions();
}


void Observable::straightAdd()
{
	count++;
	notifyLocalFunctions();
}

void Observable::straightAdd(int n_matches)
{
	count += n_matches;
	notifyLocalFunctions();
}

void Observable::subtract()
{
	if(count==0){
		cerr << "Error in observable count!! Removing from an empty observable!"
		     << "Observable named: " << obsName << endl;
		throw std::runtime_error("Observable count underflow for observable '" + obsName + "'");
	}

	count--;

	updateDependentReactions();
	notifyLocalFunctions();
}

/* Remove multiple matches fron an observable (rather than call 'subtract' a bunch of times --justin */
/* Necessary to make counters fast! */
void Observable::subtract( int n_matches )
{
	//debug
	//cout << "Observable::subtract( " << n_matches << " )" << endl;

	if (count - n_matches < 0)
	{
		cerr << "Error in observable count!! Removing " << n_matches << " matches will result in a negative match count!"
		     << "Observable named: " << obsName << endl;
		throw std::runtime_error("Observable count underflow for observable '" + obsName + "'");
	}

	// First, we subtract from our observable count
	count -= n_matches;

	updateDependentReactions();
	notifyLocalFunctions();
}

void Observable::straightSubtract()
{
	count--;
	notifyLocalFunctions();
}

void Observable::straightSubtract(int n_matches)
{
	count -= n_matches;
	notifyLocalFunctions();
}

void Observable::updateDependentReactions()
{
	// bngsim: only a count a local function reads, outside its argument or
	// through a composite rate law, can change the value it keeps
	// (System::refreshDirtyGlobalLocalFunctions).
	if (system != 0 && readByLocalFunction)
		system->noteFunctionReadCountChanged();
	System *s = n_dependentRxns > 0
			? templateMolecules[0]->getMoleculeType()->getSystem() : 0;
	for (int r=0; r<n_dependentRxns; r++)
	{
		dependentRxns[r]->markGlobalObservableDirty();
		/* During a firing this count is of no state the system is in: the
		 * rate is computed when the firing's products are counted again
		 * (issue #115). */
		if (s->holdFiringPropensityUpdate(dependentRxns[r]))
			continue;
		double old_a = dependentRxns[r]->get_a();
		double new_a = dependentRxns[r]->update_a();
		s->update_A_tot(
				dependentRxns[r], old_a, new_a);
	}
}



void Observable::getTemplateMoleculeList(int &n_templates, TemplateMolecule **&tmList)
{
	n_templates = this->n_templates;
	tmList = this->templateMolecules;
}

bool Observable::hasSpeciesCompartmentConstraints() const
{
	for (Compartment *c : termSpeciesCompartments) {
		if (c != nullptr) return true;
	}
	return false;
}
// AS-2021
void Observable::addReferenceToGlobalFunction(GlobalFunction *f) {
	f->addCounterPointer(&count);
	f->setCounterObservable(this);  // bngsim
}
void Observable::addReferenceToCompositeFunction(CompositeFunction *f) {
	f->addCounterPointer(&count);
	f->setCounterObservable(this);  // bngsim
}
void Observable::addReferenceToLocalFunction(LocalFunction *f) {
	if (f == nullptr) return;
	if (std::find(localFunctionReferences.begin(), localFunctionReferences.end(), f) ==
		localFunctionReferences.end()) {
		localFunctionReferences.push_back(f);
	}
}
// AS-2021
void Observable::addReferenceToMyself(mu::Parser *p)
{
	p->DefineVar(obsName,&count);
}
void Observable::addReferenceToMyself(string referenceName, mu::Parser *p)
{
	// bngsim: only a local function's parser reads a count under another name:
	// its own observables, through the argument, and one it reads outside it.
	readByLocalFunction=true;
	p->DefineVar(referenceName,&count);
}
void Observable::addDependentRxn(ReactionClass *r)
{
	if (r == nullptr) return;
	for (int i = 0; i < n_dependentRxns; i++) {
		if (dependentRxns[i] == r) {
			r->markReadsObservable();
			return;
		}
	}
	ReactionClass ** newDepRxns = new ReactionClass * [n_dependentRxns+1];
	for(int i=0; i<n_dependentRxns; i++) {
		newDepRxns[i] = dependentRxns[i];
	}
	newDepRxns[n_dependentRxns] = r;
	delete [] dependentRxns;
	dependentRxns = newDepRxns;
	n_dependentRxns++;
	r->markReadsObservable();
}




///////////////////////////////////////////////////////////////////////////////////////////////



MoleculesObservable::MoleculesObservable(string name, TemplateMolecule *tm) :
	Observable(name)
{
	n_templates=1;
	templateMolecules = new TemplateMolecule * [n_templates];
	templateMolecules[0]=tm;

	this->relation = nullptr;
	this->quantity = nullptr;
	this->hasStoichiometricConstraints = false;

	this->matchOnce = nullptr;
	this->hasMatchOncePattern = false;

	this->type=Observable::MOLECULES;
}
MoleculesObservable::MoleculesObservable(string name, vector <TemplateMolecule *> &tmList) :
	Observable(name)
{
	n_templates=tmList.size();
	templateMolecules = new TemplateMolecule * [n_templates];
	for(int t=0; t<n_templates; t++) {
		templateMolecules[t] = tmList.at(t);
	}

	this->relation = nullptr;
	this->quantity = nullptr;
	this->hasStoichiometricConstraints = false;

	this->matchOnce = nullptr;
	this->hasMatchOncePattern = false;

	this->type=Observable::MOLECULES;

//	cout<<" creating observable "<< name <<endl;
//	if(this->getName()=="CbpTot")
//	{
//		vector <TemplateMolecule *> tms;
//		TemplateMolecule::traverse(tmList.at(0),tms,false);
//		for(int k=0; k<tms.size(); k++)
//		{
//			tms.at(k)->printDetails(cout);
//		}
//		exit(1);
//	}

	//tmList.at(0)->printDetails(cout);
	//tmList.at(0)->printPattern(cout);
	//cout<<"-------------\n"<<endl;

}

MoleculesObservable::MoleculesObservable(string name, vector <TemplateMolecule *> &tmList, vector <string> &stochRelation, vector <int> &stochQuantity) :
	Observable(name)
{
	n_templates=tmList.size();
	templateMolecules = new TemplateMolecule * [n_templates];
	for(int t=0; t<n_templates; t++) {
		templateMolecules[t] = tmList.at(t);
	}

	relation = new int [n_templates];
	quantity = new int [n_templates];
	hasStoichiometricConstraints = false;

	matchOnce = nullptr;
	hasMatchOncePattern = false;

	for(int t=0; t<n_templates; t++) {
		if(stochRelation.at(t).empty()) {
			relation[t]=NO_RELATION;
			quantity[t]=-1;

		} else if (stochRelation.at(t).compare("==")==0) {
			relation[t]=EQUALS;
			quantity[t]=stochQuantity.at(t);
			hasStoichiometricConstraints = true;

		} else if (stochRelation.at(t).compare("!=")==0) {
			relation[t]=NOT_EQUALS;
			quantity[t]=stochQuantity.at(t);
			hasStoichiometricConstraints = true;

		} else if (stochRelation.at(t).compare(">")==0) {
			relation[t]=GREATER_THAN;
			quantity[t]=stochQuantity.at(t);
			hasStoichiometricConstraints = true;

		} else if (stochRelation.at(t).compare("<")==0) {
			relation[t]=LESS_THAN;
			quantity[t]=stochQuantity.at(t);
			hasStoichiometricConstraints = true;

		} else if (stochRelation.at(t).compare(">=")==0) {
			relation[t]=GREATOR_OR_EQUAL_TO;
			quantity[t]=stochQuantity.at(t);
			hasStoichiometricConstraints = true;

		} else if (stochRelation.at(t).compare("<=")==0) {
			relation[t]=LESS_THAN_OR_EQUAL_TO;
			quantity[t]=stochQuantity.at(t);
			hasStoichiometricConstraints = true;

		} else {
			relation[t]=NO_RELATION;
			quantity[t]=-1;
		}
	}

	this->type=Observable::MOLECULES;
}

MoleculesObservable::~MoleculesObservable()
{
	if(relation) delete [] relation;
	if(quantity) delete [] quantity;
	if(matchOnce) delete [] matchOnce;
}

void MoleculesObservable::setMatchOnce(const vector <bool> &matchOncePerTemplate)
{
	if(matchOnce) delete [] matchOnce;
	matchOnce = new bool [n_templates];
	hasMatchOncePattern = false;
	for(int t=0; t<n_templates; t++) {
		matchOnce[t] = (t < (int)matchOncePerTemplate.size()) && matchOncePerTemplate.at(t);
		if(matchOnce[t]) hasMatchOncePattern = true;
	}
}

int MoleculesObservable::countMatches(const list <Molecule *> &members) const
{
	int total = 0;
	for(int t=0; t<n_templates; t++) {
		for(auto molIter=members.begin(); molIter!=members.end(); molIter++) {
			if ( templateMolecules[t]->compare(*molIter) ) {
				total += (*molIter)->getPopulation();
				if(matchOnce && matchOnce[t]) break;
			}
		}
	}
	return total;
}


//NOTE:  cloning a molecule DOES NOT clone any dependent reactions.  You will have to
//add that again to this observable, if there are any.  This is the behaviour, because
//observables are generally only cloned in this way for local functions
Observable * MoleculesObservable::clone() {
	vector <TemplateMolecule *> tmList;
	for(int t=0; t<n_templates; t++)
		tmList.push_back(templateMolecules[t]);

	if (hasStoichiometricConstraints) {
		vector <string> stochRelation;
		vector <int> stochQuantity;
		for (int t=0; t<n_templates; t++) {
			if (relation[t] == NO_RELATION) {
				stochRelation.push_back("");
			} else if (relation[t] == EQUALS) {
				stochRelation.push_back("==");
			} else if (relation[t] == NOT_EQUALS) {
				stochRelation.push_back("!=");
			} else if (relation[t] == GREATER_THAN) {
				stochRelation.push_back(">");
			} else if (relation[t] == LESS_THAN) {
				stochRelation.push_back("<");
			} else if (relation[t] == GREATOR_OR_EQUAL_TO) {
				stochRelation.push_back(">=");
			} else if (relation[t] == LESS_THAN_OR_EQUAL_TO) {
				stochRelation.push_back("<=");
			}
			stochQuantity.push_back(quantity[t]);
		}
		auto *cloned = new MoleculesObservable(obsName+"_clone", tmList, stochRelation, stochQuantity);
		if(matchOnce) cloned->setMatchOnce(vector <bool> (matchOnce, matchOnce+n_templates));
		cloned->setTermGroupIds(termGroupIds);
		cloned->setCountUnique(countUnique);
		cloned->setTemplateAutomorphisms(templateAutomorphisms);
		cloned->setTemplateRootStabilizerAuts(templateRootStabilizerAuts);
		cloned->setTermSpeciesCompartments(termSpeciesCompartments);
		return cloned;
	}

	auto *cloned = new MoleculesObservable(obsName+"_clone",tmList);
	if(matchOnce) cloned->setMatchOnce(vector <bool> (matchOnce, matchOnce+n_templates));
	cloned->setTermGroupIds(termGroupIds);
	cloned->setCountUnique(countUnique);
	cloned->setTemplateAutomorphisms(templateAutomorphisms);
	cloned->setTemplateRootStabilizerAuts(templateRootStabilizerAuts);
	cloned->setTermSpeciesCompartments(termSpeciesCompartments);
	return cloned;
}

bool MoleculesObservable::usesComplexTracking() const
{
	if (hasMatchOncePattern) return true;
	if (hasSpeciesCompartmentConstraints()) return true;
	if (!countUnique) return false;
	for (int aut : templateAutomorphisms) {
		if (aut > 1) return true;
	}
	return false;
}

int MoleculesObservable::isObservable(Molecule *m) const
{
	const bool hasSpComps = hasSpeciesCompartmentConstraints();
	Compartment *spComp = nullptr;
	if (hasSpComps && m != nullptr) {
		spComp = (m->getComplex() != nullptr)
			? complexSpeciesCompartment(m->getComplex()->complexMembers)
			: m->getCompartment();
	}
	const bool hasAuts = countUnique && (static_cast<int>(templateAutomorphisms.size()) == n_templates);
	if (!hasAuts) {
		int matches = 0;
		for(int t=0; t<n_templates; t++) {
			if (hasSpComps && t < static_cast<int>(termSpeciesCompartments.size()) &&
				termSpeciesCompartments[t] != nullptr &&
				spComp != termSpeciesCompartments[t]) {
				continue;
			}
			const int count = countTemplateMatchesRootedAt(templateMolecules[t], m);
			if (count > 0) {
				matches += count * m->getPopulation();
			}
		}
		return matches;
	}

	const bool hasGroups = (static_cast<int>(termGroupIds.size()) == n_templates);
	auto groupOf = [&](int t) -> int { return hasGroups ? termGroupIds[t] : t; };
	int total = 0;
	for (int t = 0; t < n_templates; ) {
		const int g = groupOf(t);
		int end = t + 1;
		while (end < n_templates && groupOf(end) == g) ++end;
		if (hasSpComps && t < static_cast<int>(termSpeciesCompartments.size()) &&
			termSpeciesCompartments[t] != nullptr &&
			spComp != termSpeciesCompartments[t]) {
			t = end;
			continue;
		}

		int groupMatches = 0;
		for (int k = t; k < end; ++k) {
			const int count = countTemplateMatchesRootedAt(templateMolecules[k], m);
			if (count > 0) {
				groupMatches += count * m->getPopulation();
			}
		}
		// When matching anchored at a single molecule m (mol 0 -> m), only the
		// stabilizer subgroup {g in Aut(P) : g(0) == 0} multiplies the match
		// count on m (Orbit-Stabilizer theorem).
		const bool hasRootStabAuts =
			(static_cast<int>(templateRootStabilizerAuts.size()) == n_templates);
		const int aut = hasRootStabAuts
			? ((templateRootStabilizerAuts[t] > 0) ? templateRootStabilizerAuts[t] : 1)
			: ((templateAutomorphisms[t] > 0) ? templateAutomorphisms[t] : 1);
		if (aut > 1) {
			if (groupMatches % aut != 0) {
				throw std::runtime_error(
					"observable '" + obsName + "': match count " +
					std::to_string(groupMatches) + " is not divisible by pattern automorphism count " +
					std::to_string(aut) + " for CountUnique");
			}
			total += groupMatches / aut;
		} else {
			total += groupMatches;
		}
		t = end;
	}
	return total;
}

int MoleculesObservable::isObservableMembers(const list<Molecule *> &members) const
{
	const bool hasSpComps = hasSpeciesCompartmentConstraints();
	const bool hasAuts = countUnique && (static_cast<int>(templateAutomorphisms.size()) == n_templates);
	if (hasMatchOncePattern && !hasAuts && !hasSpComps) {
		return countMatches(members);
	}
	if (!hasStoichiometricConstraints && !hasAuts && !hasSpComps) {
		int total = 0;
		for (auto molIter = members.begin(); molIter != members.end(); ++molIter) {
			total += isObservable(*molIter);
		}
		return total;
	}

	Compartment *spComp = hasSpComps ? complexSpeciesCompartment(members) : nullptr;
	const bool hasGroups = (static_cast<int>(termGroupIds.size()) == n_templates);
	auto groupOf = [&](int t) -> int { return hasGroups ? termGroupIds[t] : t; };
	auto relationSatisfied = [](int rel, int localMatches, int qty) -> bool {
		switch (rel) {
			case EQUALS: return localMatches == qty;
			case NOT_EQUALS: return localMatches != qty;
			case GREATER_THAN: return localMatches > qty;
			case LESS_THAN: return localMatches < qty;
			case GREATOR_OR_EQUAL_TO: return localMatches >= qty;
			case LESS_THAN_OR_EQUAL_TO: return localMatches <= qty;
			default: return localMatches > 0;
		}
	};

	int total = 0;
	for (int t = 0; t < n_templates; ) {
		const int g = groupOf(t);
		int end = t + 1;
		while (end < n_templates && groupOf(end) == g) ++end;
		if (hasSpComps && t < static_cast<int>(termSpeciesCompartments.size()) &&
			termSpeciesCompartments[t] != nullptr &&
			spComp != termSpeciesCompartments[t]) {
			t = end;
			continue;
		}

		int rawMatches = 0;
		int popMatches = 0;
		for (int k = t; k < end; ++k) {
			for (auto molIter = members.begin(); molIter != members.end(); ++molIter) {
				const int count = countTemplateMatchesRootedAt(templateMolecules[k], *molIter, &members);
				if (count > 0) {
					rawMatches += count;
					popMatches += count * (*molIter)->getPopulation();
				}
			}
		}

		if (hasStoichiometricConstraints) {
			if (relation[t] != NO_RELATION) {
				if (!relationSatisfied(relation[t], rawMatches, quantity[t])) { t = end; continue; }
			} else {
				if (rawMatches == 0) { t = end; continue; }
			}
		}

		if (hasAuts) {
			const int aut = (templateAutomorphisms[t] > 0) ? templateAutomorphisms[t] : 1;
			if (aut > 1) {
				if (popMatches % aut != 0) {
					throw std::runtime_error(
						"observable '" + obsName + "': match count " +
						std::to_string(popMatches) + " is not divisible by pattern automorphism count " +
						std::to_string(aut) + " for CountUnique");
				}
				total += popMatches / aut;
			} else {
				total += popMatches;
			}
		} else {
			total += popMatches;
		}
		t = end;
	}
	return total;
}

int MoleculesObservable::isObservable(Complex *c) const
{
	return isObservableMembers(c->complexMembers);
}




///////////////////////////////////////////////////////////////////


SpeciesObservable::SpeciesObservable(string name, vector <TemplateMolecule *> &tmList, vector <string> &stochRelation, vector <int> &stochQuantity) :
	Observable(name)
{
	n_templates=tmList.size();
	templateMolecules = new TemplateMolecule * [n_templates];
	for(int t=0; t<n_templates; t++) {
		templateMolecules[t] = tmList.at(t);
	}


	relation = new int [n_templates];
	quantity = new int [n_templates];
	for(int t=0; t<n_templates; t++) {
		if(stochRelation.at(t).empty()) {
			relation[t]=NO_RELATION;
			quantity[t]=-1;

		} else if (stochRelation.at(t).compare("==")==0) {
			relation[t]=EQUALS;
			quantity[t]=stochQuantity.at(t);

		} else if (stochRelation.at(t).compare("!=")==0) {
			relation[t]=NOT_EQUALS;
			quantity[t]=stochQuantity.at(t);

		} else if (stochRelation.at(t).compare(">")==0) {
			relation[t]=GREATER_THAN;
			quantity[t]=stochQuantity.at(t);

		} else if (stochRelation.at(t).compare("<")==0) {
			relation[t]=LESS_THAN;
			quantity[t]=stochQuantity.at(t);

		} else if (stochRelation.at(t).compare(">=")==0) {
			relation[t]=GREATOR_OR_EQUAL_TO;
			quantity[t]=stochQuantity.at(t);

		} else if (stochRelation.at(t).compare("<=")==0) {
			relation[t]=LESS_THAN_OR_EQUAL_TO;
			quantity[t]=stochQuantity.at(t);

		} else {
			relation[t]=NO_RELATION;
			quantity[t]=-1;
		}
	}

	this->type=Observable::SPECIES;
}

SpeciesObservable::~SpeciesObservable()
{
	delete [] relation;
	delete [] quantity;
}


//NOTE:  cloning a molecule DOES NOT clone any dependent reactions.  You will have to
//add that again to this observable, if there are any.  This is the behaviour, because
//observables are generally only cloned in this way for local functions
Observable * SpeciesObservable::clone() {
	vector <TemplateMolecule *> tmList;
	vector <string> stochRelation;
	vector <int> stochQuantity;
	for (int t = 0; t < n_templates; t++) {
		tmList.push_back(templateMolecules[t]);
		if (relation[t] == NO_RELATION) {
			stochRelation.push_back("");
		} else if (relation[t] == EQUALS) {
			stochRelation.push_back("==");
		} else if (relation[t] == NOT_EQUALS) {
			stochRelation.push_back("!=");
		} else if (relation[t] == GREATER_THAN) {
			stochRelation.push_back(">");
		} else if (relation[t] == LESS_THAN) {
			stochRelation.push_back("<");
		} else if (relation[t] == GREATOR_OR_EQUAL_TO) {
			stochRelation.push_back(">=");
		} else if (relation[t] == LESS_THAN_OR_EQUAL_TO) {
			stochRelation.push_back("<=");
		} else {
			stochRelation.push_back("");
		}
		stochQuantity.push_back(quantity[t]);
	}
	auto *cloned = new SpeciesObservable(obsName + "_clone", tmList, stochRelation, stochQuantity);
	cloned->setTermGroupIds(termGroupIds);
	cloned->setCountUnique(countUnique);
	cloned->setTermSpeciesCompartments(termSpeciesCompartments);
	return cloned;
}

int SpeciesObservable::isObservable(Molecule* /*m*/) const
{
	cerr<<"Comparing a Species observable '"<<obsName<<"' to a molecule!"<<endl;
	cerr<<"You can only compare Species observable to a complex!"<<endl;
	throw std::runtime_error("Cannot compare Species observable '" + obsName + "' to a single molecule");
}

int SpeciesObservable::isObservableMembers(const list<Molecule *> &members) const
{
	if (members.empty()) return 0;
	const int pop = members.front()->getPopulation();
	bool complexIsPopulation = false;
	for (auto molIter = members.begin(); molIter != members.end(); ++molIter) {
		if ((*molIter)->isPopulationType()) {
			complexIsPopulation = true;
			break;
		}
	}
	const bool hasSpComps = hasSpeciesCompartmentConstraints();
	Compartment *spComp = hasSpComps ? complexSpeciesCompartment(members) : nullptr;
	const bool hasGroups = (static_cast<int>(termGroupIds.size()) == n_templates);
	auto groupOf = [&](int t) -> int { return hasGroups ? termGroupIds[t] : t; };

	int matches = 0;
	for (int t = 0; t < n_templates; ) {
		const int g = groupOf(t);
		int end = t + 1;
		while (end < n_templates && groupOf(end) == g) ++end;
		if (complexIsPopulation) {
			bool termTargetsPopulation = false;
			for (int k = t; k < end; ++k) {
				if (templateMolecules[k]->getMoleculeType()->isPopulationType()) {
					termTargetsPopulation = true;
					break;
				}
			}
			// Particle-only Species terms must not evaluate against or
			// short-circuit CountUnique on population proxy complexes.
			if (!termTargetsPopulation) {
				t = end;
				continue;
			}
		}
		if (hasSpComps && t < static_cast<int>(termSpeciesCompartments.size()) &&
			termSpeciesCompartments[t] != nullptr &&
			spComp != termSpeciesCompartments[t]) {
			t = end;
			continue;
		}

		if (relation[t] == NO_RELATION) {
			bool matched = false;
			for (int k = t; k < end && !matched; ++k) {
				for (auto molIter = members.begin(); molIter != members.end(); ++molIter) {
					if (templateMolecules[k]->compare(*molIter)) {
						matches += (*molIter)->getPopulation();
						matched = true;
						break;
					}
				}
			}
			if (countUnique && matched) break;
		} else {
			int localMatches = 0;
			for (int k = t; k < end; ++k) {
				for (auto molIter = members.begin(); molIter != members.end(); ++molIter) {
					if (templateMolecules[k]->compare(*molIter)) {
						localMatches++;
					}
				}
			}
			if (relation[t] == EQUALS) {
				if (localMatches == quantity[t]) { matches += pop; }
			} else if (relation[t] == NOT_EQUALS) {
				if (localMatches != quantity[t]) { matches += pop; }
			} else if (relation[t] == GREATER_THAN) {
				if (localMatches > quantity[t]) { matches += pop; }
			} else if (relation[t] == LESS_THAN) {
				if (localMatches < quantity[t]) { matches += pop; }
			} else if (relation[t] == GREATOR_OR_EQUAL_TO) {
				if (localMatches >= quantity[t]) { matches += pop; }
			} else if (relation[t] == LESS_THAN_OR_EQUAL_TO) {
				if (localMatches <= quantity[t]) { matches += pop; }
			}
			if (countUnique) break;
		}
		t = end;
	}
	return matches;
}

int SpeciesObservable::isObservable(Complex *c) const
{
	if (c == nullptr) return 0;
	return isObservableMembers(c->complexMembers);
}


