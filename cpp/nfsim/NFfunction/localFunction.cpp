/*
 * localFunction.cpp
 *
 *  Created on: Dec 4, 2008
 *      Author: msneddon
 */


#include "NFfunction.hh"
#include <algorithm>
#include <cctype>
#include <stdexcept>






using namespace std;
using namespace NFcore;
// NFSIM_USE_EXPRTK is gone (WO-3b). mu::Parser is the shared-evaluator shim in
// nfsim_funcparser.h and is referenced explicitly, so no using-directive.

namespace {

std::string normalizeTimeCalls(const std::string& expression, bool allowBareT = true) {
	std::string normalized;
	normalized.reserve(expression.size());
	std::size_t index = 0;
	while (index < expression.size()) {
		const unsigned char first = static_cast<unsigned char>(expression[index]);
		if (std::isalpha(first) || expression[index] == '_') {
			const std::size_t start = index++;
			while (index < expression.size()) {
				const unsigned char current = static_cast<unsigned char>(expression[index]);
				if (!std::isalnum(current) && expression[index] != '_') break;
				++index;
			}
			const std::string token = expression.substr(start, index - start);
			std::size_t lookahead = index;
			while (lookahead < expression.size() &&
				   std::isspace(static_cast<unsigned char>(expression[lookahead]))) {
				++lookahead;
			}
			if ((token == "time" || (allowBareT && token == "t")) && lookahead < expression.size() &&
				expression[lookahead] == '(') {
				std::size_t close = lookahead + 1;
				while (close < expression.size() &&
					   std::isspace(static_cast<unsigned char>(expression[close]))) {
					++close;
				}
				if (close < expression.size() && expression[close] == ')') {
					normalized += token;
					index = close + 1;
					continue;
				}
			}
			normalized.append(expression, start, index - start);
			continue;
		}
		normalized.push_back(expression[index++]);
	}
	return normalized;
}

} // namespace



list <Molecule *> LocalFunction::molList;
list <Molecule *>::iterator LocalFunction::molIter;


string LocalFunction::getName() const {
	return this->name;
}
string LocalFunction::getNiceName() const {
	return nicename;
}
string LocalFunction::getExpression() const {
	return originalExpression;
}
string LocalFunction::getParsedExpression() const {
	return parsedExpression;
}



LocalFunction::LocalFunction(System *s,
					string name,
					string originalExpression,
					string parsedExpression,
					vector <string> &args,
					vector <string> &varRefNames,
					vector <string> &varObservableNames,
					vector <Observable *> & varObservables,
					vector <int> &varRefScope,
					vector <string> paramNames)
{
//	cout<<"Attempting to create local function: "<<name<<endl;

	//Some checks to make sure we are doing things ok
	if(args.size()>1) {
		cerr<<"For efficiency, local functions currently support a maximum of 1 argument."<<endl;
		throw std::runtime_error("LocalFunction '" + name + "' supports at most 1 argument");
	}
	if(args.size()<1) {
		cerr<<"When creating a local Function, ERROR!! there were no args, so it is a global function."<<endl;
		throw std::runtime_error("LocalFunction '" + name + "' requires 1 argument");
	}

	//Do the basics first...
	this->name = name;
	this->originalExpression=originalExpression;
	this->parsedExpression=parsedExpression;
	// default to false
	this->isEverEvaluatedOnSpeciesScope=false;
	this->isTimeDependent=false;
	this->readsGlobalObservable=false;
	for(unsigned int i=0; i<varRefScope.size(); i++) {
		if(varRefScope.at(i)==-1) {
			this->readsGlobalObservable=true;
			break;
		}
	}
	// remember the system
	this->system = s;

	//Move the vectors into our neat little arrays
	this->n_args=args.size();
	this->argNames = new string[n_args];
	for(unsigned int i=0; i<n_args; i++) {
		this->argNames[i]=args.at(i);
	}

	this->n_varRefs=varRefNames.size();
	this->varRefNames = new string[n_varRefs];
	this->varObservableNames = new string[n_varRefs];
	this->varLocalObservables = new Observable *[n_varRefs];
	this->varRefScope = new int[n_varRefs];
	for(unsigned int i=0; i<n_varRefs; i++) {
		this->varRefNames[i] = varRefNames.at(i);
		this->varObservableNames[i] = varObservableNames.at(i);
		this->varLocalObservables[i] = varObservables.at(i);
		this->varRefScope[i] = varRefScope.at(i);
	}

	this->n_params=paramNames.size();
	this->paramNames = new string[n_params];
	for(unsigned int i=0; i<n_params; i++) {
		this->paramNames[i] = paramNames.at(i);
	}

	//now assemble the nicename
	nicename = this->name + "(";
	for(unsigned int i=0;i<n_args; i++) {
		if(i==0) nicename+=argNames[i];
		else nicename+=","+argNames[i];
	}
	nicename+=")";

	p=0;

	// AS-2021: local TFUN state mirrors GlobalFunction/CompositeFunction.
	this->fileFunc = false;
	this->interpolationMethod = "linear";
	this->currInd = 0;
	this->dataLen = 0;
	this->sysPtr = NULL;
	this->ctrType = "";
	this->ctrName = "";
	this->counterParamName = "";
	this->counterObservable = NULL;
	this->counterVarRefIndex = -1;


	//Identify the type II molecules - those molecules that when changed
	//cause this function to change
	vector <TemplateMolecule *> tmList;
	vector <MoleculeType *> addedMoleculeTypes;

//	cout<<"Now remembering type II molecules..."<<endl;
	bool hasAdded = false;
	for(unsigned int i=0; i<n_varRefs; i++) {

		//Go through each template molecule from each observable, and remember the moleculetypes
		//that we will need to keep track of
		TemplateMolecule **tmHeads=0; int n_tmHeads=0;
		if(varRefScope[i]==-1) {//handle global scopes
			s->getObservableByName(this->varObservableNames[i])->getTemplateMoleculeList(n_tmHeads,tmHeads);
			for(int k=0; k<n_tmHeads; k++) {
				TemplateMolecule::traverse(tmHeads[k],tmList,TemplateMolecule::FIND_ALL);
			}
		} else { //handle local scopes
			this->varLocalObservables[i]->getTemplateMoleculeList(n_tmHeads,tmHeads);
			for(int k=0; k<n_tmHeads; k++) {
				TemplateMolecule::traverse(tmHeads[k],tmList,TemplateMolecule::FIND_ALL);
			}
		}
		//cout<<"traversed obs "<<i<<" and found: "<<tmList.size()<<" templates\n";

		for(unsigned int t=0; t<tmList.size(); t++) {
			MoleculeType *mt = tmList.at(t)->getMoleculeType();

			//Make sure we haven't added this molecule type before
			hasAdded = false;
			for(unsigned int m=0; m<addedMoleculeTypes.size(); m++) {
				if(addedMoleculeTypes.at(m)==mt) {
					hasAdded=true; break;
				}
			}
			if(!hasAdded) {
				addedMoleculeTypes.push_back(mt);
			//	cout<<"remembering: "<<mt->getName()<<endl;
			}
			//else {
			//	cout<<"ignoring: "<<mt->getName()<<endl;
			//}
		}
		tmList.clear();
	}

	//Now actually remember them (and make sure they remember us...)
	n_typeIImolecules = addedMoleculeTypes.size();
	typeII_mol = new MoleculeType * [n_typeIImolecules];
	for(int m=0; m<n_typeIImolecules; m++) {
		int index = addedMoleculeTypes.at(m)->addLocalFunc_TypeII(this);
		typeII_mol[m]=addedMoleculeTypes.at(m);
		this->typeII_localFunctionIndex.push_back(index);
	}

}

// set/get whether this evaluates on complex complex
bool LocalFunction::getEvaluateComplexScope() const {
	return isEverEvaluatedOnSpeciesScope;
};
void LocalFunction::setEvaluateComplexScope( bool val ) {
	isEverEvaluatedOnSpeciesScope=val;
	if ( !system->getEvaluateComplexScopedLocalFunctions() && val ) {
		// warn user that complex-scoped evaluations are disabled.
		cout<<"Warning! LocalFunction argument has complex scope, but complex-scoped local functions"<<endl;
		cout<<"  are disabled. Remove '-nocslf' argument to enable complex-scoped evaluation!"<<endl;
	}
};


void LocalFunction::prepareForSimulation(System *s) {

	//Finally, we can create the local function
	try {
		this->system = s;
		p=FuncFactory::create();

		//Give the local observable to the function so it can be used
		for(unsigned int i=0; i<n_varRefs; i++) {
			if(this->varRefScope[i]==-1) { //for global variables, use the global observable
				s->getObservableByName(this->varObservableNames[i])->addReferenceToMyself(this->varRefNames[i],p);
			} else { //for local observables, use this function's observable
				this->varLocalObservables[i]->addReferenceToMyself(this->varRefNames[i],p);
			}
		}

		//Set the constant values
		for(unsigned int i=0; i<this->n_params; i++) {
			p->DefineConst(this->paramNames[i],s->getParameter(paramNames[i]));
		}

		std::string expression = this->parsedExpression;
		if (this->isTimeDependent) {
			double *currentTime = s->getCurrentTimePtr();
			p->DefineVar("time", currentTime);
			const bool tIsUserSymbol =
				s->hasParameter("t") ||
				s->getObservableByName("t") != nullptr ||
				s->getGlobalFunctionByName("t") != nullptr ||
				s->getCompositeFunctionByName("t") != nullptr ||
				s->getLocalFunctionByName("t") != nullptr;
			if (!tIsUserSymbol) {
				p->DefineVar("t", currentTime);
			}
			expression = normalizeTimeCalls(expression, !tIsUserSymbol);
		}
		if (this->fileFunc && !this->ctrName.empty()) {
			p->DefineConst(this->ctrName, 0.0);
		}

		//Finally, we can set the expression
		p->SetExpr(expression);
		if (this->fileFunc) {
			if (this->counterVarRefIndex >= 0) {
				this->fileUpdate(0.0);
			} else {
				this->fileUpdate();
			}
		}

	//Catch anything that goes astray
	} catch (mu::Parser::exception_type &e) {
		cout<<"Error creating local function "<<name<<" in class LocalFunction!!  This is what happened:"<<endl;
		cout<< "  "<<e.GetMsg() << endl;
		throw std::runtime_error("Error creating LocalFunction '" + name + "': " + e.GetMsg());
	}
}


double LocalFunction::evaluateWithoutUpdating(Molecule *m, int scope)
{
	if (scope == LocalFunction::SPECIES) {
		if (!isEverEvaluatedOnSpeciesScope) {
			return this->evaluateWithoutUpdating(m, LocalFunction::MOLECULE);
		}
		if (!system->getEvaluateComplexScopedLocalFunctions()) {
			return 0;
		}

		std::list<Molecule *> speciesMolecules;
		m->traverseBondedNeighborhood(speciesMolecules, ReactionClass::NO_LIMIT);
		for (unsigned int i = 0; i < n_varRefs; ++i) {
			if (varLocalObservables[i] != 0) varLocalObservables[i]->clear();
		}
		for (unsigned int i = 0; i < n_varRefs; ++i) {
			if (varLocalObservables[i] == 0) continue;
			if (varLocalObservables[i]->getType() == Observable::MOLECULES) {
				if (varLocalObservables[i]->usesComplexTracking()) {
					auto *molObs = static_cast<MoleculesObservable *>(varLocalObservables[i]);
					varLocalObservables[i]->straightAdd(
						molObs->isObservableMembers(speciesMolecules));
				} else {
					for (Molecule *speciesMolecule : speciesMolecules) {
						varLocalObservables[i]->straightAdd(
							varLocalObservables[i]->isObservable(speciesMolecule));
					}
				}
			} else if (varLocalObservables[i]->getType() == Observable::SPECIES) {
				auto *specObs = static_cast<SpeciesObservable *>(varLocalObservables[i]);
				varLocalObservables[i]->straightAdd(
					specObs->isObservableMembers(speciesMolecules));
			} else {
				throw std::runtime_error("Unsupported observable type in LocalFunction::evaluateWithoutUpdating");
			}
		}
		updateTfunForEvaluation();
		double value = FuncFactory::Eval(p);
		return value;
	}

	if (scope == LocalFunction::MOLECULE) {
		std::list<Molecule *> speciesMolecules;
		bool traversed = false;
		for (unsigned int i = 0; i < n_varRefs; ++i) {
			if (varLocalObservables[i] == 0) continue;
			varLocalObservables[i]->clear();
			if (varLocalObservables[i]->getType() == Observable::MOLECULES) {
				const int matches = varLocalObservables[i]->isObservable(m);
				varLocalObservables[i]->straightAdd(matches);
			} else if (varLocalObservables[i]->getType() == Observable::SPECIES) {
				if (!traversed) {
					m->traverseBondedNeighborhood(speciesMolecules, ReactionClass::NO_LIMIT);
					traversed = true;
				}
				auto *specObs = static_cast<SpeciesObservable *>(varLocalObservables[i]);
				varLocalObservables[i]->straightAdd(
					specObs->isObservableMembers(speciesMolecules));
			} else {
				throw std::runtime_error("Unsupported observable type in LocalFunction::evaluateWithoutUpdating");
			}
		}
		updateTfunForEvaluation();
		double value = FuncFactory::Eval(p);
		return value;
	}

	throw std::runtime_error("Internal error in LocalFunction::evaluateWithoutUpdating(): unknown scope");
}


double LocalFunction::getValue(Molecule *m, int scope)
{
	if (isTimeDependent) {
		return this->evaluateWithoutUpdating(m, scope);
	}
	//cout<<"getting local function value: "<<this->nicename<<endl;
	//cout<<"using molecule: "<<m->getUniqueID()<<" with scope: "<<scope<<endl;

	if(scope==LocalFunction::SPECIES) {
		if (this->fileFunc && this->counterVarRefIndex < 0) {
			this->fileUpdate();
		}
		//cout<<"Species scope"<<endl;
		for(unsigned int ti=0; ti<typeI_mol.size(); ti++) {
			//cout << "this molecule has type: " << m->getMoleculeTypeName() << endl;
			//cout << "current typeI_mol is: " << typeI_mol.at(ti)->getName() << endl;
			if(m->getMoleculeType()==typeI_mol.at(ti)) {
				return m->getLocalFunctionValue(typeI_localFunctionIndex.at(ti));
			}
		}
		LocalFunctionException lfe;
		lfe.setType1_Mol(&typeI_mol);
		throw lfe;

	} else if(scope==LocalFunction::MOLECULE) {
		//cout<<"Molecule scope."<<endl;

		//For each of our variables
		std::list<Molecule *> speciesMolecules;
		bool traversed = false;
		for(unsigned int i=0; i<n_varRefs; i++) {
			if(varLocalObservables[i]!=0) {   //If it is local
				varLocalObservables[i]->clear();  //clear it first
				if(varLocalObservables[i]->getType()==Observable::MOLECULES) {
					const int matches = varLocalObservables[i]->isObservable(m);
					varLocalObservables[i]->straightAdd(matches);
				} else if(varLocalObservables[i]->getType()==Observable::SPECIES) {
					if (!traversed) {
						m->traverseBondedNeighborhood(speciesMolecules, ReactionClass::NO_LIMIT);
						traversed = true;
					}
					auto *specObs = static_cast<SpeciesObservable *>(varLocalObservables[i]);
					varLocalObservables[i]->straightAdd(specObs->isObservableMembers(speciesMolecules));
				} else {
					throw std::runtime_error("Unsupported observable type in LocalFunction::getValue");
				}
			}
		}


		//Recalculate the function
		updateTfunForEvaluation();
		double newValue = FuncFactory::Eval(p);
		//cout<<"*"<<this->name<<" "<<newValue<<"\n";
		// bngsim: a value taken afresh, as evaluateOn takes one
		if (readsGlobalObservable && system) system->noteGlobalLocalFunctionEvaluated();
		return newValue;


	} else {
		throw std::runtime_error("Internal error in LocalFunction::getValue(): unknown scope");
	}

	cout<<"Internal error in LocalFunction::evaluateOn()! Trying to evaluate a function with unknown scope."<<endl;
	return -1;

}



//This only accepts one molecule, because there can only be one argument
//if we can have multiple arguments, this must be extended to have an
//array of molecules (as in a composite function evaluation)
double LocalFunction::evaluateOn(Molecule *m, int scope) {
	if (readsGlobalObservable && system) system->noteGlobalLocalFunctionEvaluated();  // bngsim

	//cout<<"evaluating local function: "<<this->nicename<<endl;
	//this->printDetails(m->getMoleculeType()->getSystem());
	//cout<<"using molecule: "<<m->getUniqueID()<<" with scope: "<<scope<<endl;

	if(scope==LocalFunction::SPECIES) {

		if(!isEverEvaluatedOnSpeciesScope) {
			return this->evaluateOn(m, LocalFunction::MOLECULE);
		}

		if(!system->getEvaluateComplexScopedLocalFunctions()) {
			return 0;
		}

		molList.clear();

		//cout<<"from local function"<<endl;
		m->traverseBondedNeighborhood(molList,ReactionClass::NO_LIMIT);


		//First, clear out all the observables
		for(unsigned int i=0; i<n_varRefs; i++) {
			if(varLocalObservables[i]!=0) {
				varLocalObservables[i]->clear();
			}
		}

		//recompute the observables
		for(unsigned int i=0; i<n_varRefs; i++) {
			if(varLocalObservables[i]==0) continue;
			if(varLocalObservables[i]->getType()==Observable::MOLECULES) {
				if (varLocalObservables[i]->usesComplexTracking()) {
					auto *molObs = static_cast<MoleculesObservable *>(varLocalObservables[i]);
					varLocalObservables[i]->straightAdd(molObs->isObservableMembers(molList));
				} else {
					for(molIter=molList.begin(); molIter!=molList.end(); molIter++) {
						const int matches = varLocalObservables[i]->isObservable((*molIter));
						varLocalObservables[i]->straightAdd(matches);
					}
				}
			} else if(varLocalObservables[i]->getType()==Observable::SPECIES) {
				auto *specObs = static_cast<SpeciesObservable *>(varLocalObservables[i]);
				varLocalObservables[i]->straightAdd(specObs->isObservableMembers(molList));
			} else {
				throw std::runtime_error("Unsupported observable type in LocalFunction::evaluateOn");
			}
		}

		//evaluate the function
		updateTfunForEvaluation();
		double newValue = FuncFactory::Eval(p);


		//Here we have to notify the type I molecules that this function has changed
		//Update the molecules (Type I) that needed this function evaluated...
		for(molIter=molList.begin(); molIter!=molList.end(); molIter++) {
			for(unsigned int ti=0; ti<typeI_mol.size(); ti++) {
				if((*molIter)->getMoleculeType()==typeI_mol.at(ti)) {
					(*molIter)->setLocalFunctionValue(newValue,this->typeI_localFunctionIndex.at(ti));
					(*molIter)->updateDORRxnValues();
				}
			}
		}

		//cout<<"*"<<this->name<<" "<<newValue<<"\n";
		return newValue;

	} else if(scope==LocalFunction::MOLECULE) {
		//cout<<"evaluating on Molecule scope."<<endl;


		std::list<Molecule *> speciesMolecules;
		bool traversed = false;
		for(unsigned int i=0; i<n_varRefs; i++) {
			if(varLocalObservables[i]!=0) {   //If it is local
				varLocalObservables[i]->clear();  //clear it first
				if(varLocalObservables[i]->getType()==Observable::MOLECULES) {
					const int matches = varLocalObservables[i]->isObservable(m);
					varLocalObservables[i]->straightAdd(matches);
				} else if(varLocalObservables[i]->getType()==Observable::SPECIES) {
					if (!traversed) {
						m->traverseBondedNeighborhood(speciesMolecules, ReactionClass::NO_LIMIT);
						traversed = true;
					}
					auto *specObs = static_cast<SpeciesObservable *>(varLocalObservables[i]);
					varLocalObservables[i]->straightAdd(specObs->isObservableMembers(speciesMolecules));
				} else {
					throw std::runtime_error("Unsupported observable type in LocalFunction::evaluateOn");
				}
			}
		}

		//Recalculate the function
		updateTfunForEvaluation();
		double newValue = FuncFactory::Eval(p);
		//cout<<this->name<<" "<<newValue<<"\n";

		//Update the function values
		for(unsigned int ti=0; ti<typeI_mol.size(); ti++) {
			if(m->getMoleculeType()==typeI_mol.at(ti)) {
				m->setLocalFunctionValue(newValue,this->typeI_localFunctionIndex.at(ti));
				m->updateDORRxnValues();
			}
		}

		//cout<<name<<" "<<newValue<<"\n";
	//	this->printDetails(m->getMoleculeType()->getSystem());
		return newValue;


	} else {
		throw std::runtime_error("Internal error in LocalFunction::evaluateOn(): unknown scope");
	}

	return -1;
}

double LocalFunction::evaluateOn(Molecule *m, const list <Molecule *> &members) {
	if (readsGlobalObservable && system) system->noteGlobalLocalFunctionEvaluated();  // bngsim
	if(!isEverEvaluatedOnSpeciesScope) {
		return this->evaluateOn(m, LocalFunction::MOLECULE);
	}

	if(!system->getEvaluateComplexScopedLocalFunctions()) {
		return 0;
	}

	for(unsigned int i=0; i<n_varRefs; i++) {
		if(varLocalObservables[i]!=0) {
			varLocalObservables[i]->clear();
		}
	}

	for(unsigned int i=0; i<n_varRefs; i++) {
		if(varLocalObservables[i]==0) continue;
		if(varLocalObservables[i]->getType()==Observable::MOLECULES) {
			auto *molObs = static_cast<MoleculesObservable *>(varLocalObservables[i]);
			if (molObs->usesComplexTracking() || molObs->countsPerComplex()) {
				varLocalObservables[i]->straightAdd(molObs->isObservableMembers(members));
			} else {
				for(list<Molecule *>::const_iterator memberIter=members.begin();
						memberIter!=members.end(); ++memberIter) {
					const int matches = varLocalObservables[i]->isObservable(*memberIter);
					varLocalObservables[i]->straightAdd(matches);
				}
			}
		} else if(varLocalObservables[i]->getType()==Observable::SPECIES) {
			auto *specObs = static_cast<SpeciesObservable *>(varLocalObservables[i]);
			varLocalObservables[i]->straightAdd(specObs->isObservableMembers(members));
		} else {
			throw std::runtime_error("Unsupported observable type in LocalFunction::evaluateOn");
		}
	}

	updateTfunForEvaluation();
	double newValue = FuncFactory::Eval(p);
	for(list<Molecule *>::const_iterator memberIter=members.begin();
			memberIter!=members.end(); ++memberIter) {
		for(unsigned int ti=0; ti<typeI_mol.size(); ti++) {
			if((*memberIter)->getMoleculeType()==typeI_mol.at(ti)) {
				(*memberIter)->setLocalFunctionValue(
						newValue, this->typeI_localFunctionIndex.at(ti));
				(*memberIter)->updateDORRxnValues();
			}
		}
	}

	return newValue;
}

//This version accepts a complex and evaluates the LocalFunction with SPECIES scope.
double LocalFunction::evaluateOn(Complex *c) {
	if (readsGlobalObservable && system) system->noteGlobalLocalFunctionEvaluated();  // bngsim

	if (!isEverEvaluatedOnSpeciesScope) {
		// If this is a molecule-scoped function, we still might want to update
		// all molecules in the complex if this was called.
		double val = 0;
		for ( molIter = (c->complexMembers).begin(); molIter!=(c->complexMembers).end(); ++molIter) {
			val = this->evaluateOn((*molIter), LocalFunction::MOLECULE);
		}
		return val;
	}

	if(!system->getEvaluateComplexScopedLocalFunctions()) {
		return 0;
	}

	//First, clear out all the observables
	for(unsigned int i=0; i<n_varRefs; i++) {
		if (varLocalObservables[i]!=0) {
			varLocalObservables[i]->clear();
		}
	}

	//recompute the observables
	for(unsigned int i=0; i<n_varRefs; i++) {
		if(varLocalObservables[i]==0) continue;
		if(varLocalObservables[i]->getType()==Observable::MOLECULES) {
			auto *molObs = static_cast<MoleculesObservable *>(varLocalObservables[i]);
			if (molObs->usesComplexTracking() || molObs->countsPerComplex()) {
				varLocalObservables[i]->straightAdd(molObs->isObservableMembers(c->complexMembers));
			} else {
				for ( molIter = (c->complexMembers).begin(); molIter!=(c->complexMembers).end(); ++molIter) {
					const int matches = varLocalObservables[i]->isObservable((*molIter));
					varLocalObservables[i]->straightAdd(matches);
				}
			}
		} else if(varLocalObservables[i]->getType()==Observable::SPECIES) {
			auto *specObs = static_cast<SpeciesObservable *>(varLocalObservables[i]);
			varLocalObservables[i]->straightAdd(specObs->isObservableMembers(c->complexMembers));
		} else {
			throw std::runtime_error("Unsupported observable type in LocalFunction::evaluateOn(Complex*)");
		}
	}

	//evaluate the function
	updateTfunForEvaluation();
	double newValue = FuncFactory::Eval(p);

	//Here we have to notify the type I molecules that this function has changed
	//Update the molecules (Type I) that needed this function evaluated...
	for (molIter=(c->complexMembers).begin(); molIter!=(c->complexMembers).end(); ++molIter) {
		for ( unsigned int ti=0; ti<typeI_mol.size(); ti++) {
			if ((*molIter)->getMoleculeType()==typeI_mol.at(ti)) {
				(*molIter)->setLocalFunctionValue(newValue,this->typeI_localFunctionIndex.at(ti));
				(*molIter)->updateDORRxnValues();
			}
		}
	}
	return newValue;
}


//Recompute this function's cached value on every molecule that can carry it.
//Called when a system observable this function reads has changed, so cached
//type-II values (and the DOR rate factors derived from them) follow the
//observable instead of going stale (ruleworld/nfsim#104).
void LocalFunction::refreshTypeIIValues() {
	if (p == NULL || system == NULL) return;
	std::set<int> refreshedComplexes;
	for (MoleculeType *mt : typeI_mol) {
		if (mt == 0) continue;
		for (int m = 0; m < mt->getMoleculeCount(); m++) {
			Molecule *mol = mt->getMolecule(m);
			if (mol == 0 || !mol->isAlive()) continue;
			if (isEverEvaluatedOnSpeciesScope && system->isUsingComplex()) {
				const int complexId = mol->getComplexID();
				if (complexId >= 0 && !refreshedComplexes.insert(complexId).second) continue;
				this->evaluateOn(mol, LocalFunction::SPECIES);
			} else {
				this->evaluateOn(mol, isEverEvaluatedOnSpeciesScope ?
					LocalFunction::SPECIES : LocalFunction::MOLECULE);
			}
		}
	}
}


LocalFunction::~LocalFunction() {

	delete [] argNames;
	delete [] paramNames;


	for(unsigned int i=0; i<n_varRefs; i++) {
		delete varLocalObservables[i];
	}

	delete [] varRefNames;
	delete [] varObservableNames;
	delete [] varRefScope;
	delete [] varLocalObservables;
	delete [] typeII_mol;


	if(p!=NULL) delete p;
}


// AS-2021: local TFUN support.  Keep interpolation and counter behavior
// aligned with the existing global/composite function implementations.
void LocalFunction::loadParamFile(string filePath)
{
	string callerName = this->name + " in class LocalFunction";
	NFutil::TimeSeries ts = NFutil::loadTimeSeries(filePath, callerName);
	this->data.push_back(ts.time);
	this->data.push_back(ts.values);
}

void LocalFunction::setCtrName(string name)
{
	this->ctrName = name;
}

void LocalFunction::setInterpolationMethod(string method)
{
	string normalized = method;
	std::transform(normalized.begin(), normalized.end(), normalized.begin(),
		[](unsigned char c) { return static_cast<char>(std::tolower(c)); });
	if (normalized.empty()) normalized = "linear";
	if (normalized != "linear" && normalized != "step") {
		cerr << "Error preparing function " << name << " in class LocalFunction!!" << endl;
		cerr << "Unsupported TFUN interpolation method '" << method << "'." << endl;
		throw std::runtime_error("Unsupported TFUN interpolation method '" + method + "' in LocalFunction '" + name + "'");
	}
	this->interpolationMethod = normalized;
}

void LocalFunction::setCounterFromTime(System *s)
{
	this->counterVarRefIndex = -1;
	this->isTimeDependent = true;
	this->addSystemPointer(s);
}

void LocalFunction::setCounterFromParameter(System *s, string paramName)
{
	this->ctrType = "Parameter";
	this->sysPtr = s;
	this->counterParamName = paramName;
	this->counterObservable = NULL;
	this->counterVarRefIndex = -1;
}

void LocalFunction::setCounterFromObservable(Observable *observable)
{
	if (observable == NULL) {
		cerr << "Error preparing function " << name << " in class LocalFunction!!" << endl;
		cerr << "Observable TFUN counter is null." << endl;
		throw std::runtime_error("Observable TFUN counter is null in LocalFunction '" + name + "'");
	}
	this->ctrType = "Observable";
	this->counterObservable = observable;
	this->counterVarRefIndex = -1;
	this->sysPtr = NULL;
	this->counterParamName = "";
	observable->addReferenceToLocalFunction(this);
}

bool LocalFunction::setCounterFromLocalObservable(const string &observableName, int scope)
{
	for (unsigned int i = 0; i < n_varRefs; ++i) {
		if (varObservableNames[i] == observableName && varRefScope[i] == scope &&
			varLocalObservables[i] != NULL) {
			this->ctrType = "LocalObservable";
			this->counterVarRefIndex = static_cast<int>(i);
			this->counterObservable = NULL;
			this->sysPtr = NULL;
			this->counterParamName = "";
			return true;
		}
	}
	return false;
}

void LocalFunction::updateTfunForEvaluation()
{
	if (!this->fileFunc) return;
	if (this->counterVarRefIndex >= 0) {
		this->fileUpdate(static_cast<double>(this->varLocalObservables[this->counterVarRefIndex]->getCount()));
	} else {
		this->fileUpdate();
	}
}

void LocalFunction::addSystemPointer(System *s)
{
	this->ctrType = "System";
	this->sysPtr = s;
	this->counterObservable = NULL;
}

void LocalFunction::enableFileDependency(string filePath, string method)
{
	try {
		this->loadParamFile(filePath);
	} catch (exception const & e) {
		throw std::runtime_error("Error preparing function " + name +
			" in class LocalFunction!!\n" + std::string(e.what()));
	}
	this->filePath = filePath;
	this->fileFunc = true;
	this->currInd = 0;
	this->dataLen = static_cast<int>(data[0].size());
	if (!method.empty()) {
		this->setInterpolationMethod(method);
	}
}

void LocalFunction::enableInlineDependency(const vector<double> &xs,
		const vector<double> &ys, string method)
{
	this->data.clear();
	this->data.push_back(xs);
	this->data.push_back(ys);
	this->filePath = "<inline>";
	this->fileFunc = true;
	this->setInterpolationMethod(method);
	this->currInd = 0;
	this->dataLen = static_cast<int>(xs.size());
}

double LocalFunction::getCounterValue()
{
	double ctrVal = 0.0;
	if (ctrType == "System") {
		if (this->sysPtr == NULL) {
			throw std::runtime_error("System TFUN counter pointer is null in LocalFunction '" + name + "'");
		}
		ctrVal = this->sysPtr->getCurrentTime();
	} else if (ctrType == "Observable") {
		if (this->counterObservable == NULL) {
			throw std::runtime_error("Observable TFUN counter is null in LocalFunction '" + name + "'");
		}
		ctrVal = this->counterObservable->getCount();
	} else if (ctrType == "Parameter") {
		if (this->sysPtr == NULL || this->counterParamName.empty()) {
			throw std::runtime_error("Parameter TFUN counter is not configured in LocalFunction '" + name + "'");
		}
		ctrVal = this->sysPtr->getParameter(counterParamName);
	} else {
		throw std::runtime_error("TFUN counter type '" + ctrType + "' is not supported in LocalFunction '" + name + "'");
	}
	return ctrVal;
}

void LocalFunction::refreshObservableCounter()
{
	if (!fileFunc || p == NULL || counterObservable == NULL || system == NULL) return;

	std::set<int> refreshedComplexes;
	for (MoleculeType *moleculeType : typeI_mol) {
		for (int index = 0; index < moleculeType->getMoleculeCount(); ++index) {
			Molecule *molecule = moleculeType->getMolecule(index);
			if (molecule == NULL || !molecule->isAlive()) continue;

			if (isEverEvaluatedOnSpeciesScope && system->isUsingComplex()) {
				const int complexId = molecule->getComplexID();
				if (complexId >= 0 && !refreshedComplexes.insert(complexId).second) continue;
				evaluateOn(molecule, LocalFunction::SPECIES);
			} else {
				evaluateOn(molecule, isEverEvaluatedOnSpeciesScope ?
					LocalFunction::SPECIES : LocalFunction::MOLECULE);
			}
		}
	}
}

void LocalFunction::fileUpdate()
{
	this->fileUpdate(this->getCounterValue());
}

void LocalFunction::fileUpdate(double ctrVal)
{
	if (data.size() < 2 || data[0].empty()) {
		throw std::runtime_error("Data for TFUN file update is empty or malformed in LocalFunction '" + this->name + "'");
	}
	double y = tfun_interpolate_value(data[0], data[1], interpolationMethod, ctrVal);
	p->DefineConst(ctrName, y);
}




/*void LocalFunction::setEvaluationLevel(int eLevel) {

	if(eLevel<0 || eLevel>1) {
		cout<<"Error when setting evaluation level of function: "<<getNiceName();
		cout<<"\nEvaluation level given was:"<<eLevel<<" but currently only supports levels of 0 or 1."<<endl;
		throw std::runtime_error("NFsim function runtime error at line 878");
	}

	this->evaluationLevel = eLevel;
}*/


//This function is generally called by a DOR reaction class once the
//DOR reaction class has established that the value of this function
//is required for some moleculetype...
void LocalFunction::addTypeIMoleculeDependency(MoleculeType *mt) {

	//First, make sure we haven't added this bad boy yet
	for(unsigned int i=0; i<this->typeI_mol.size(); i++) {
		if(typeI_mol.at(i)==mt) return;
	}

	//First, add myself to the moleculeType
	int index = mt->addLocalFunc_TypeI(this);
	this->typeI_mol.push_back(mt);
	this->typeI_localFunctionIndex.push_back(index);
}

/*
int LocalFunction::getIndexOfTypeIFunctionValue(Molecule *m) {

	for(unsigned int i=0; i<this->typeI_mol.size(); i++) {
		if(typeI_mol.at(i)==m->getMoleculeType()) return this->typeI_localFunctionIndex.at(i);
	}
	cout<<"Error when getting the index of a Type I function value in LocalFunction:"<<endl;
	cout<<"Could not find the molecule type: '"<<m->getMoleculeType()->getName()<<"' as a type I molecule of this function: "<<this->getNiceName()<<endl;
	throw std::runtime_error("NFsim function runtime error at line 909");
}
*/


void LocalFunction::updateParameters(System *s)
{
	cout<<"Updating parameters for function: "<<name<<endl;
	for(unsigned int i=0; i<n_params; i++) {
		p->DefineConst(paramNames[i],s->getParameter(paramNames[i]));
	}
}

void LocalFunction::printDetails(System *s)
{
	cout<<"Local Function: "+this->nicename+"\n";
	cout<<" = "<<this->originalExpression<<endl;
	cout<<" parsed expression = "<<this->parsedExpression<<endl;
	cout<<" ever evaluated on complex scope? "<<isEverEvaluatedOnSpeciesScope <<endl;

	cout<<"   -Variable References:"<<endl;
	for(unsigned int i=0; i<n_varRefs; i++) {
		if(varRefScope[i]==-1) {
			cout<<"         "<<varObservableNames[i]<<" (scope=global): ";
			cout<<s->getObservableByName(varRefNames[i])->getCount()<<endl;
		} else {
			cout<<"         "<<varObservableNames[i]<<" (scope=";
			cout<<argNames[varRefScope[i]]<<") last evaluated to: ";
			cout<<varLocalObservables[i]->getCount()<<endl;
		}
	}

	if(n_params>0) {
		cout<<"   -Constant Parameters:"<<endl;
		for(unsigned int i=0; i<n_params; i++) {
			cout<<"         "<<paramNames[i]<<" = " << s->getParameter(paramNames[i])<<endl;
		}
	}

	cout<<"   -Type II Molecules (this function depends on these molecules):"<<endl;
	for(int i=0; i<this->n_typeIImolecules; i++) {
		cout<<"         "<<typeII_mol[i]->getName()<<endl;
	}

	cout<<"   -Type I Molecules (molecules in a dor rxn that depend on this function):"<<endl;
	for(unsigned int i=0; i<typeI_mol.size(); i++) {
		cout<<"         "<<typeI_mol.at(i)->getName()<<endl;
	}


	if(p!=0)
		cout<<"   Function last evaluated to: "<<FuncFactory::Eval(p)<<endl;
}
