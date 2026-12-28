#ifdef __CDT_PARSER__
#define CLOCKS_PER_SEC
#endif


#include "NFcore.hh"
#include "compartment.hh"
#include "systemSnapshot.hh"

#include <algorithm>
#include <cmath>
#include <math.h>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include "../NFscheduler/NFstream.h"
#include "../NFscheduler/Scheduler.h"

using namespace std;
using namespace NFcore;
namespace NFcore { bool shadowOn(); extern long long shadowEvent; }

int System::NULL_EVENT_COUNTER = 0;

// Checked where the name becomes a file name, not when a System is built:
// a model's name comes from its file name and may hold "..", and a host that
// embeds NFsim never writes a file named for it.
void System::validateOutputName(const string &name)
{
	if (name.find("..") != string::npos || name.find("/") != string::npos ||
	    name.find("\\") != string::npos || name.find(":") != string::npos) {
		throw runtime_error("Path traversal detected in System name.");
	}
}


System::System(string name)
{
	this->name = name;
	this->a_tot = 0;
	current_time = 0;
	nextReaction = 0;
	this->useComplex = false;     // NETGEN -- is this needed?
	// NETGEN
	allComplexes.setSystem( this );
	allComplexes.setUseComplex( false );

	this->numberPerQuantityUnit = 0.0;
	this->hasSpeciesCompartmentPatternsFlag = false;
	this->hasSurfaceCompartmentFlag = false;

	this->outputGlobalFunctionValues=false;
	this->globalMoleculeLimit = 100000;
	this->outputMoleculeTypesFile=false;
	this->outputRxnFiringCountsFile=false;
	rxnIndexMap=0;
	useBinaryOutput=false;
	outputEventCounter=false;
	globalEventCounter=0;
	onTheFlyObservables=true;
	outputMoleculeTypesFile=false;
	outputRxnFiringCountsFile=false;
	universalTraversalLimit=-1;
	ds=0;
	selector = 0;
	csvFormat = false;
	anyRxnTagged = false;
	evaluateComplexScopedLocalFunctions = false;
	connectivityFlag = false;
	trackConnected = false;
	printConnected = false;
	trackRxnNumber = false;
	lastRxnTime = 0.0;
	max_cpu_time = -1;
	savedSnapshot = 0;
	hasTimeDependentFunctions = false;
	hasContinuousTimeFunctions = false;
	energyFunction = 0;
}


System::System(string name, bool useComplex)
{
	this->name = name;
	this->a_tot = 0;
	current_time = 0;
	nextReaction = 0;

	this->useComplex = useComplex;    // NETGEN -- is this needed?
	// NETGEN
	allComplexes.setSystem( this );
	allComplexes.setUseComplex( useComplex );

	this->numberPerQuantityUnit = 0.0;
	this->hasSpeciesCompartmentPatternsFlag = false;
	this->hasSurfaceCompartmentFlag = false;

	this->outputGlobalFunctionValues=false;
	this->globalMoleculeLimit = 100000;
	this->outputMoleculeTypesFile=false;
	this->outputRxnFiringCountsFile=false;

	rxnIndexMap=0;
	useBinaryOutput=false;
	onTheFlyObservables=true;
	outputEventCounter=false;
	globalEventCounter=0;
	universalTraversalLimit=-1;
	outputMoleculeTypesFile=false;
	outputRxnFiringCountsFile=false;
	ds=0;
	selector = 0;
	csvFormat = false;
	anyRxnTagged = false;
	evaluateComplexScopedLocalFunctions = false;
	connectivityFlag = false;
	trackConnected = false;
	printConnected = false;
	trackRxnNumber = false;
	lastRxnTime = 0.0;
	max_cpu_time = -1;
	savedSnapshot = 0;
	hasTimeDependentFunctions = false;
	hasContinuousTimeFunctions = false;
	energyFunction = 0;
}

System::System(string name, bool useComplex, int globalMoleculeLimit)
{
	this->name = name;
	this->a_tot = 0;
	current_time = 0;
	nextReaction = 0;
	this->useComplex = useComplex;  // NETGEN -- is this needed?
	// NETGEN
	allComplexes.setSystem( this );
	allComplexes.setUseComplex( useComplex );

	this->numberPerQuantityUnit = 0.0;
	this->hasSpeciesCompartmentPatternsFlag = false;
	this->hasSurfaceCompartmentFlag = false;

	this->globalMoleculeLimit=globalMoleculeLimit;
	this->outputGlobalFunctionValues=false;
	this->outputMoleculeTypesFile=false;
	this->outputRxnFiringCountsFile=false;

	rxnIndexMap=0;
	useBinaryOutput=false;
	outputEventCounter=false;
	globalEventCounter=0;
	onTheFlyObservables=true;
	outputMoleculeTypesFile=false;
	outputRxnFiringCountsFile=false;
	universalTraversalLimit=-1;
	ds=0;
	selector = 0;
	csvFormat = false;
	anyRxnTagged = false;
	evaluateComplexScopedLocalFunctions = false;
	connectivityFlag = false;
	trackConnected = false;
	printConnected = false;
	trackRxnNumber = false;
	lastRxnTime = 0.0;
	max_cpu_time = -1;
	savedSnapshot = 0;
	hasTimeDependentFunctions = false;
	hasContinuousTimeFunctions = false;
	energyFunction = 0;
}



System::~System()
{
	clearPendingCompletions();
	// TemplateMolecule's failed-match cache is process-global and keyed by raw
	// pointers.  Clear it before teardown so a later System cannot reuse stale
	// entries after allocator address reuse.
	TemplateMolecule::clearMatchCache();

	if(ds!=0) delete ds;

	if(selector!=0) delete selector;

	if(energyFunction!=0) delete energyFunction;

	//Delete the rxnIndexMap array
	if(rxnIndexMap!=NULL) {
		for(unsigned int r=0; r<allReactions.size(); r++)
			if(rxnIndexMap[r]!=NULL) { delete [] rxnIndexMap[r]; }
		delete [] rxnIndexMap;
	}

	//Need to delete reactions
	ReactionClass *r;
	while(allReactions.size()>0)
	{
		r = allReactions.back();
		allReactions.pop_back();
		delete r;
	}

	//Delete all observables of this type that exist
	Observable *o;
	while(obsToOutput.size()>0)
	{
		o = obsToOutput.back();
		obsToOutput.pop_back();
		delete o;
	}


	//Delete all MoleculeTypes (which deletes all molecules and templates)
	MoleculeType *s;
	while(allMoleculeTypes.size()>0)
	{
		s = allMoleculeTypes.back();
		allMoleculeTypes.pop_back();
		delete s;
	}


	//Delete all the complexes
	/* Complexes are managed by ComplexList now
	Complex *c;
	while(allComplexes.size()>0)
	{
		c = allComplexes.back();
		allComplexes.pop_back();
		delete c;
	}
    */

	// Delete all compartments
	for (map<string, Compartment*>::iterator compIter = compartments.begin(); compIter != compartments.end(); ++compIter) {
		delete compIter->second;
	}
	compartments.clear();

	GlobalFunction *gf;
	while(this->globalFunctions.size()>0)
	{
		gf = globalFunctions.back();
		globalFunctions.pop_back();
		delete gf;
	}

	LocalFunction *lf;
	while(this->localFunctions.size()>0)
	{
		lf = localFunctions.back();
		localFunctions.pop_back();
		delete lf;
	}

	CompositeFunction *cf;
	while(this->compositeFunctions.size()>0)
	{
		cf = compositeFunctions.back();
		compositeFunctions.pop_back();
		delete cf;
	}


	nextReaction = 0;


	//Need to delete reactions
	Outputter *op;
	while(allOutputters.size()>0)
	{
		op = allOutputters.back();
		allOutputters.pop_back();
		delete op;
	}

	//Close our connections to output files
	outputFileStream.close();

	propensityDumpStream.close();

	if (savedSnapshot != 0) {
		delete savedSnapshot;
	}
}

void System::setUsingComplex(bool val)
{
	// Issue #49: When auto-enabling complex bookkeeping for Species observables,
	// we need to ensure it's properly initialized throughout the system, not just
	// a flag flip.
	useComplex = val;
	allComplexes.setUseComplex(val);
	
	// If enabling complex bookkeeping, retroactively assign complex IDs to all
	// existing molecules that don't have them yet (those created before complex
	// bookkeeping was enabled will have ID_complex = -1)
	if (val) {
		std::vector<Molecule*> newlyTracked;
		for (unsigned int mt = 0; mt < allMoleculeTypes.size(); ++mt) {
			MoleculeType * molType = allMoleculeTypes.at(mt);
			int numMols = molType->getMoleculeCount();
			for (int m = 0; m < numMols; ++m) {
				Molecule * mol = molType->getMolecule(m);
				mol->setUseComplex(true);
				// If molecule doesn't have a complex ID assigned yet, assign one
				if (mol->getComplexID() == -1) {
					int complexID = allComplexes.createComplex(mol);
					mol->setComplexID(complexID);
					newlyTracked.push_back(mol);
				}
			}
		}
		// Seed molecules created before complex tracking may already be bonded
		// into multi-molecule species; merge each connected component so
		// complex counts and per-complex matching see the true complex size.
		for (Molecule * mol : newlyTracked) {
			if (mol->getBoundComponentMask() == 0 && mol->getDegree() == 0) continue;
			std::list<Molecule*> members;
			mol->traverseBondedNeighborhood(members, ReactionClass::NO_LIMIT);
			Complex *primary = mol->getComplex();
			if (primary == 0) continue;
			for (Molecule *member : members) {
				Complex *other = member->getComplex();
				if (other != 0 && other != primary) {
					primary->mergeWithList(other);
				}
			}
		}
	}
}

void System::setCurrentTime(double time)
{
	current_time = time;
	invalidatePendingEvent();
}

void System::setOutputToBinary()
{
	this->useBinaryOutput = true;
	if(outputFileStream.is_open()) {
		outputFileStream.close();
		cerr<<"Error!! You are trying to switch the output of this system to Binary, but\n";
		cerr<<"you already have an open file stream that is not binary!  The results are\n";
		cerr<<"therefore unpredictable.  It would be better if you fix this problem first.\n";
		cerr<<"This problem is caused when you call 'setOutputToBinary()' after you call\n";
		cerr<<"registerOutputFileLocation().\n";
		cerr<<"So I'm just going to stop now."<<endl;
		throw std::runtime_error("NFsim System error at line 328");
	}
}

void System::turnOff_OnTheFlyObs() {
	this->onTheFlyObservables=false;
	for(rxnIter = allReactions.begin(); rxnIter != allReactions.end(); rxnIter++ )
		(*rxnIter)->turnOff_OnTheFlyObs();
}

int System::getNumOfSpeciesObs() const {
	return (int)speciesObservables.size();
}
Observable * System::getSpeciesObs(int index) const
{
	return speciesObservables.at(index);
}


void System::registerOutputFileLocation(string filename)
{
	if(outputFileStream.is_open()) { outputFileStream.close(); }
	if(useBinaryOutput) {
		outputFileStream.open((filename).c_str(), ios_base::out | ios_base::binary | ios_base::trunc);

		if(!outputFileStream.is_open()) {
			cerr<<"Error in System!  cannot open output stream to file "<<filename<<". "<<endl;
			cerr<<"quitting."<<endl;
			throw std::runtime_error("NFsim System error at line 356");
		}

		//ios_base::out -- Set for output only
		//ios_base::binary --  Set output to binary
		//ios_base::trunc --  Truncate the file - that is overwrite anything that was already there

		//Also, output a header file to keep track of the number
		NFstream headerFile;
		int tabCount=0;
		headerFile.open((filename+".head").c_str());
		headerFile<<"#\tTime"; tabCount++;
		// the observables in the order outputAllObservableCounts() writes them
		for(obsIter = obsToOutput.begin(); obsIter != obsToOutput.end(); obsIter++) {
			headerFile<<"\t"<<(*obsIter)->getName();
			tabCount++;
		}
		if(outputGlobalFunctionValues)
			for( functionIter = globalFunctions.begin(); functionIter != globalFunctions.end(); functionIter++ ) {
				headerFile<<"\t"<<(*functionIter)->getNiceName();
				tabCount++;
			}
		if(outputEventCounter)  headerFile<<"\tEventCounter";
		headerFile<<endl;
		for(int t=0; t<tabCount; t++) headerFile<<"\t";
		headerFile.close();

	} else {
		outputFileStream.open(filename.c_str());

		if(!outputFileStream.is_open()) {
			cerr<<"Error in System!  cannot open output stream to file "<<filename<<". "<<endl;
			cerr<<"quitting."<<endl;
			throw std::runtime_error("NFsim System error at line 391");
		}

		outputFileStream.setf(ios::scientific);
		outputFileStream.precision(8);
	}

}

/*
 * Print reaction info if -rlog flag is given
 * Note reactions can be tagged in BioNetGen or PySB or from the command line using the rtag flag
 * @author: Rasi Subramaniam
 */
void System::registerReactionFileLocation(string filename)
{
	if (reactionOutputFileStream.is_open()) { reactionOutputFileStream.close(); }
	reactionOutputFileStream.open(filename.c_str());

	if(!reactionOutputFileStream.is_open()) {
		cerr<<"Error in System!  cannot open output stream to file "<<filename<<". "<<endl;
		cerr<<"quitting."<<endl;
		throw std::runtime_error("NFsim System error at line 413");
	}

	reactionOutputFileStream.setf(ios::fixed);
	reactionOutputFileStream.precision(6);
	// AS2023 - enable event tracking
	setReactionTrackingStatus(true);
}

void System::registerMoleculeTypeFileLocation(string filename) {
	if (moleculeTypeFileStream.is_open()) { moleculeTypeFileStream.close(); }
	moleculeTypeFileStream.open(filename.c_str());

	if(!moleculeTypeFileStream.is_open()) {
		cerr<<"Error in System!  cannot open output stream to file "<<filename<<". "<<endl;
		cerr<<"quitting."<<endl;
		throw std::runtime_error("NFsim System error at line 429");
	}

	moleculeTypeFileStream.setf(ios::dec);
	moleculeTypeFileStream.precision(2);
	// print header for file
	moleculeTypeFileStream << "mol_type_id" << "\t" << "mol_type" << endl;
}

void System::registerRxnListFileLocation(string filename) {
	if (rxnListFileStream.is_open()) { rxnListFileStream.close(); }
	rxnListFileStream.open(filename.c_str());

	if(!rxnListFileStream.is_open()) {
		cerr<<"Error in System!  cannot open output stream to file "<<filename<<". "<<endl;
		cerr<<"quitting."<<endl;
		throw std::runtime_error("NFsim System error at line 445");
	}

	rxnListFileStream.setf(ios::dec);
	rxnListFileStream.precision(2);
	// print header for file
	rxnListFileStream <<
			"rxn" << "\t" <<
			"n_firings" << "\t" <<
			"name" << endl;
}

void System::registerConnectedRxnFileLocation(string filename)
{
	if (connectedRxnFileStream.is_open()) { connectedRxnFileStream.close(); }
	connectedRxnFileStream.open(filename.c_str());

	if(!connectedRxnFileStream.is_open()) {
		cerr<<"Error in System!  cannot open output stream to file "<<filename<<". "<<endl;
		cerr<<"quitting."<<endl;
		throw std::runtime_error("NFsim System error at line 465");
	}

	connectedRxnFileStream.setf(ios::scientific);
	connectedRxnFileStream.precision(8);
	// print header for file
	connectedRxnFileStream <<
			"line" << "\t" <<
			"rxn" << "\t" <<
			"mol" << "\t" <<
			"mol_id" << "\t" <<
			"con_rxn" << "\t" <<
			"old_a" << "\t" <<
			"new_a" <<
			endl;
}

void System::registerListOfConnectedRxnFileLocation(string filename)
{
	if (connectedRxnListFileStream.is_open()) { connectedRxnListFileStream.close(); }
	connectedRxnListFileStream.open(filename.c_str());

	if(!connectedRxnListFileStream.is_open()) {
		cerr<<"Error in System!  cannot open output stream to file "<<filename<<". "<<endl;
		cerr<<"quitting."<<endl;
		throw std::runtime_error("NFsim System error at line 490");
	}

	connectedRxnListFileStream.setf(ios::scientific);
	connectedRxnListFileStream.precision(8);
	// print header for file
	connectedRxnListFileStream <<
			"rxn_id" << "\t" <<
			"rxn_name" << "\t" <<
			"connected_rxn_id" << "\t" <<
			"con_rxn_name" <<
			endl;
}


void System::tagReaction(unsigned int rID) {

	if(rID<0 || rID>=this->allReactions.size() ) {
		cerr<<"!!! Error when trying to tag reaction with reaction ID "<<rID<<endl;
		cerr<<"!!! Reaction with that ID does not exist."<<endl;
		cerr<<"!!! quitting now."<<endl;
		throw std::runtime_error("NFsim System error at line 511");
	}
	allReactions.at(rID)->tag();


}


void System::addObservableForOutput(Observable *o) {
	o->setSystem(this);
	if(o->usesComplexTracking() || o->countsPerComplex())
		this->speciesObservables.push_back(o);
	this->obsToOutput.push_back(o);
}


int System::addMoleculeType(MoleculeType *MoleculeType)
{
	allMoleculeTypes.push_back(MoleculeType);
	return (allMoleculeTypes.size()-1);
}


void System::addReaction(ReactionClass *reaction)
{
	if(this->universalTraversalLimit>0)
		reaction->setTraversalLimit(universalTraversalLimit);

	reaction->init();
	allReactions.push_back(reaction);
}

void System::addNecessaryUpdateReaction(ReactionClass *reaction)
{
	reaction->init();
	allReactions.push_back(reaction);
	necessaryUpdateRxns.push_back(reaction);
}

bool System::needsWholeComplexTraversal() const {
	for (unsigned int r=0; r<allReactions.size(); r++) {
		if (allReactions[r]->hasDisjointReactantPattern() ||
				allReactions[r]->hasMoveConnectedTransform())
			return true;
	}
	// Molecules observables are updated only for product molecules. Species
	// observables are evaluated on whole product complexes, and reactant
	// filters when a rule fires, so neither needs the traversal.
	for (unsigned int m=0; m<allMoleculeTypes.size(); m++) {
		MoleculeType *mt = allMoleculeTypes[m];
		for (int o=0; o<mt->getNumOfMolObs(); o++) {
			int n = 0;
			TemplateMolecule **tmList = 0;
			mt->getMolObs(o)->getTemplateMoleculeList(n, tmList);
			for (int t=0; t<n; t++) {
				if (tmList[t]->getN_connectedTo() > 0) return true;
			}
		}
	}
	return false;
}

void System::setUniversalTraversalLimit(int utl) {
	this->universalTraversalLimit = utl;
	for(rxnIter = allReactions.begin(); rxnIter != allReactions.end(); rxnIter++ )
		(*rxnIter)->setTraversalLimit(utl);

}



void System::addOutputter(Outputter *op) {
	this->allOutputters.push_back(op);
	op->outputHeader();
}
void System::dumpOutputters() {
	for(unsigned int i=0; i<allOutputters.size(); i++) {
		allOutputters.at(i)->output();
	}
}


void System::setDumpOutputter(DumpSystem *ds) {
	this->ds=ds;
}
void System::tryToDump() {
	if(ds!=0)
		ds->tryToDump(this->current_time);
}



bool System::addGlobalFunction(GlobalFunction *gf)
{
	for( GlobalFunction *existing : globalFunctions )
		if(gf->getName()==existing->getName()) return false;
	this->globalFunctions.push_back(gf);
	return true;
}


ReactionClass * System::getReactionByName(string rName)
{
	for(rxnIter = allReactions.begin(); rxnIter != allReactions.end(); rxnIter++ )
	{
		//(*molTypeIter)->printDetails(); //<<endl;
		if((*rxnIter)->getName()==rName)
		{
			return (*rxnIter);
		}
	}
	return 0;
	cerr<<"!!! warning !!! cannot find reaction type name '"<< rName << "' in System: '"<<this->name<<"'"<<endl;
	throw std::runtime_error("NFsim System error at line 624");
}



MoleculeType * System::getMoleculeTypeByName(string mName)
{
	for( molTypeIter = allMoleculeTypes.begin(); molTypeIter != allMoleculeTypes.end(); molTypeIter++ )
	{
		//(*molTypeIter)->printDetails(); //<<endl;
		if((*molTypeIter)->getName()==mName)
		{
			return (*molTypeIter);
		}
	}
	throw std::runtime_error("!!! warning !!! cannot find molecule type name '" + mName + "' in System: '" + this->name + "'");
}


Molecule * System::getMoleculeByUid(int uid)
{
	// AS2023 - we normally want warnings to be on
	return this->getMoleculeByUid(uid, true);
}
// AS2023 - alternative call sig to turn off warnings if we want to
Molecule * System::getMoleculeByUid(int uid, bool warn)
{
	for( molTypeIter = allMoleculeTypes.begin(); molTypeIter != allMoleculeTypes.end(); molTypeIter++ )
	{
		//(*molTypeIter)->printDetails(); //<<endl;
		for(int m=0; m<(*molTypeIter)->getMoleculeCount(); m++)
		{
				if( (*molTypeIter)->getMolecule(m)->getUniqueID() == uid)
					return (*molTypeIter)->getMolecule(m);
		}
	}
	if (warn) {
		cerr<<"!!! warning !!! cannot find active molecule with unique ID '"<< uid << "' in System: '"<<this->name<<"'"<<endl;
	}	
	return 0;
}

int System::getNumOfMolecules()
{
	int sum=0;
	for( molTypeIter = allMoleculeTypes.begin(); molTypeIter != allMoleculeTypes.end(); molTypeIter++ )
		sum+=(*molTypeIter)->getMoleculeCount();
	return sum;
}


void System::beginMembershipMutationCapture()
{
	++membershipMutationGeneration;
	if (membershipMutationGeneration == 0) ++membershipMutationGeneration;
	membershipEventMutations.clear();
	newMembershipMolecules.clear();
	membershipMutationCaptureActive = true;
}

void System::endMembershipMutationCapture()
{
	membershipMutationCaptureActive = false;
}

void System::recordMembershipBondMutation(Molecule *m1, int c1,
		Molecule *m2, int c2, bool added)
{
	if (!membershipMutationCaptureActive || m1 == 0 || m2 == 0) return;
	MembershipEventMutation mutation;
	mutation.kind = added ? MembershipEventMutation::BOND_ADD
			: MembershipEventMutation::BOND_DEL;
	mutation.type1 = m1->getMoleculeType();
	mutation.component1 = c1;
	mutation.type2 = m2->getMoleculeType();
	mutation.component2 = c2;
	membershipEventMutations.push_back(mutation);
}

void System::recordMembershipStateMutation(Molecule *m, int component,
		int oldState, int newState)
{
	if (!membershipMutationCaptureActive || m == 0 || oldState == newState) return;
	MembershipEventMutation mutation;
	mutation.kind = MembershipEventMutation::STATE_CHANGE;
	mutation.type1 = m->getMoleculeType();
	mutation.component1 = component;
	mutation.oldState = oldState;
	mutation.newState = newState;
	membershipEventMutations.push_back(mutation);
}

void System::recordNewMembershipMolecule(Molecule *m)
{
	if (!membershipMutationCaptureActive || m == 0) return;
	newMembershipMolecules.insert(m);
}


Compartment * System::getCompartment(string id) const
{
	map<string, Compartment*>::const_iterator it = compartments.find(id);
	if (it != compartments.end()) return it->second;
	return NULL;
}

bool System::hasStaticUnitSizedCompartments() const {
	if (numberPerQuantityUnit > 0.0 && numberPerQuantityUnit != 1.0) return false;
	for (map<string, Compartment*>::const_iterator it = compartments.begin(); it != compartments.end(); ++it) {
		const Compartment *compartment = it->second;
		if (compartment == NULL || compartment->getSize() != 1.0 ||
			compartment->isDynamicSize()) return false;
	}
	return true;
}

bool System::hasPlacementIndependentCompartmentSizes(double& size, int& dimension) const {
	if (compartments.empty()) return false;
	map<string, Compartment*>::const_iterator first = compartments.begin();
	const Compartment *firstCompartment = first->second;
	if (firstCompartment == NULL) return false;
	const double firstSize = firstCompartment->getSize();
	if (!std::isfinite(firstSize) || firstSize <= 0.0) return false;

	if (compartments.size() == 1) {
		// A single compartment forces the wildcard's placement, so the factor
		// is 1/size^(n-1) regardless of how the size is tracked.  Time-dependent
		// sizes cannot be refreshed by NFsim, so they are refused here.
		if (firstCompartment->isTimeDependentSize()) return false;
		size = firstSize;
		dimension = firstCompartment->getSpatialDimensions();
		return true;
	}

	// Multiple compartments: the placement only cancels if every compartment
	// shares one size AND refreshes identically.  A static set (no parameter,
	// expression, or time dependence) is trivially consistent; a set backed by
	// one shared parameter name refreshes in lockstep.  Expression- and
	// time-backed sets are refused because NFsim cannot prove two evaluators
	// stay equal.
	//
	// The compartment dimensions are deliberately not compared here.  The
	// dimension selects which reactant compartment is the anchor, but the
	// conversion factor is the product of the remaining compartment sizes, so
	// one shared size makes the factor size^(n-1) for every placement whatever
	// mix of 2-D, 3-D and other compartments a placement spans.
	const int firstDimension = firstCompartment->getSpatialDimensions();
	if (firstCompartment->hasSizeExpression() || firstCompartment->isDynamicSize() !=
			!firstCompartment->getSizeParameterName().empty()) return false;
	const bool sharedParameter = !firstCompartment->getSizeParameterName().empty();
	const string firstParameter = firstCompartment->getSizeParameterName();
	for (map<string, Compartment*>::const_iterator it = compartments.begin(); it != compartments.end(); ++it) {
		const Compartment *compartment = it->second;
		if (compartment == NULL) return false;
		if (compartment->getSize() != firstSize) return false;
		if (compartment->hasSizeExpression() || compartment->isDynamicSize()) return false;
		if (sharedParameter && compartment->getSizeParameterName() != firstParameter) return false;
	}
	size = firstSize;
	dimension = firstDimension;
	return true;
}

void System::addCompartment(Compartment* comp)
{
	if (comp == NULL) return;
	compartments[comp->getId()] = comp;
	if (comp->getSpatialDimensions() == 2) hasSurfaceCompartmentFlag = true;
}

Compartment * System::getDefaultCompartment() const
{
	// For now, if there's only one compartment, treat it as the default
	if (compartments.size() == 1) {
		return compartments.begin()->second;
	}
	return NULL;
}



int System::getMolObsCount(int moleculeTypeIndex, int observableIndex) const
{
	return allMoleculeTypes.at(moleculeTypeIndex)->getMolObsCount(observableIndex);
}






//When you are ready to run the simulation (meaning that all moleculeTypes
//all molecules, and all reactions have been created and registered with
//the system) call this function to populate all the reactant lists and
//observables.
void System::prepareForSimulation()
{
	invalidatePendingEvent();
	if (selector != 0) {
		delete selector;
		selector = 0;
	}
	if (rxnIndexMap != NULL) {
		for (unsigned int r = 0; r < allReactions.size(); r++) {
			if (rxnIndexMap[r] != NULL) { delete [] rxnIndexMap[r]; }
		}
		delete [] rxnIndexMap;
		rxnIndexMap = 0;
	}


	cout<<"preparing simulation..."<<endl;
	//Note!!  : the order of preparing the system matters!  You have to prepare
	//some things before others, because certain things require other

	//First, set the observables up correctly, so when functions evaluate, they get the
	//correct values
	//for(molTypeIter = allMoleculeTypes.begin(); molTypeIter != allMoleculeTypes.end(); molTypeIter++ ) {
	//	(*molTypeIter)->addAllToObservables();
	//}

	//First, we have to prep all the functions...
	for( GlobalFunction *gf : globalFunctions )
		gf->prepareForSimulation(this);

  	//cout<<"here 1..."<<endl;

  	for(unsigned int f=0; f<localFunctions.size(); f++)
  		localFunctions.at(f)->prepareForSimulation(this);

  	//cout<<"here 2..."<<endl;

  	for(unsigned int f=0; f<compositeFunctions.size(); f++)
  		compositeFunctions.at(f)->prepareForSimulation(this);

	// The molecule types whose type-II functions include one read with complex
	// scope. Reading the XML set that scope, and each local function registered
	// the types it counts when it was made.
	// The molecule types that carry the value of such a function (its type-I
	// molecule types, a composite rate law's included) are flagged by type ID.
	complexScopedTypeIIMoleculeTypes.clear();
	carriesComplexScopedFunction.assign(allMoleculeTypes.size(), 0);
	for (unsigned int m = 0; m < allMoleculeTypes.size(); m++) {
		MoleculeType *mt = allMoleculeTypes.at(m);
		for (int i = 0; i < mt->getNumOfTypeIIFunctions(); i++) {
			if (mt->getTypeIILocalFunction(i)->getEvaluateComplexScope()) {
				complexScopedTypeIIMoleculeTypes.push_back(mt);
				break;
			}
		}
		for (int i = 0; i < mt->getNumOfTypeIFunctions(); i++) {
			if (mt->getTypeILocalFunction(i)->getEvaluateComplexScope()) {
				carriesComplexScopedFunction.at(m) = 1;
				break;
			}
		}
	}

  	//cout<<"here 3..."<<endl;
    //this->printAllFunctions();

  	// now we prepare all reactions
	rxnIndexMap = new int * [allReactions.size()];
  	for(unsigned int r=0; r<allReactions.size(); r++)
  	{

		rxnIndexMap[r] = new int[allReactions.at(r)->getNumOfReactants()];
  		allReactions.at(r)->setRxnId(r);
  	}

	/* Reaction selector choice.  DirectSelector is a linear prefix scan over
	 * every reaction channel, so its per-event cost grows with the rule count;
	 * on the indexed translation models that is the dominant per-event term.
	 * LogClassSelector is composition-rejection: it scans only the active
	 * log2 propensity classes (bounded by a constant) and then rejection-samples
	 * within the chosen class, giving per-event cost independent of the number
	 * of rules. */
	if (getenv("NFSIM_LOGSEL") != 0)
		this->selector = new LogClassSelector(allReactions, this);
	else
		this->selector = new DirectSelector(allReactions, this);

	for (auto *reaction : allReactions)
		reaction->setConnectivityFlag(connectivityFlag);

	// Infer connected reactions if asked to do so from command line
  	// Arvind Rasi Subramaniam
  	if (connectivityFlag) {
		// resize connected reactions map and intialize to false
		 connectedReactions = vector <vector <bool> > (allReactions.size(),
				vector <bool> (allReactions.size(), false));
		  for(unsigned int r=0; r<allReactions.size(); r++)
		  {
			// Arvind Rasi Subramaniam
			allReactions.at(r)->identifyConnectedReactions();
			if ((r + 1) % 10 == 0) {
				cout << "Connectivity inferred for " << r + 1 << " reactions."
						<< endl;
			}
			// prepare the connected reaction map for quick lookup
			for (int r2 = 0; r2 < allReactions.at(r)->getNumConnectedRxns();
					r2++) {
				int rxn2_id =
						allReactions.at(r)->getconnectedRxn(r2)->getRxnId();
				connectedReactions[r][rxn2_id] = true;
			}
			  // print connected reactions if given the switch
			if (!this->getPrintConnected()) continue;
			for (int r2 = 0; r2 < allReactions.at(r)->getNumConnectedRxns();
					r2++) {
				this->getConnectedRxnListFileStream() << r << "\t"
						<< allReactions.at(r)->getName() << "\t" // << r << "\t"
						<< allReactions.at(r)->getconnectedRxn(r2)->getRxnId()
						<< "\t"
						<< allReactions.at(r)->getconnectedRxn(r2)->getName()
						<< endl;
			}
		  }
  	}

	
  	//cout<<"here 4..."<<endl;

	//This means we aren't going to add any more molecules to the system, so prep the rxns
	for(rxnIter = allReactions.begin(); rxnIter != allReactions.end(); rxnIter++ ) {
		// Functions are prepared above, so functional/DOR propensities can now
		// be evaluated safely by later volume-factor refreshes.
		(*rxnIter)->enablePropensityUpdates();
		(*rxnIter)->prepareForSimulation();
	}

	//cout<<"here 5..."<<endl;

	//If there are local functions to be had, make sure we set up those local function lists in the molecules
	//before we try to add molecules to reactant lists
	if(this->localFunctions.size()>0) {
	  	for( molTypeIter = allMoleculeTypes.begin(); molTypeIter != allMoleculeTypes.end(); molTypeIter++ )
	  		(*molTypeIter)->setUpLocalFunctionListForMolecules();
	}

	//cout<<"here 6..."<<endl;


	//prep each molecule type for the simulation
	//
	// Each molecule type counts its molecules into the observables one at a
	// time, so every count but the last is of no state the system is in: no
	// rate that reads an observable is computed from one. recompute_A_tot()
	// below computes every rate from the counted state (issue #162).
	beginDeferredFiringPropensityUpdates();
	for( molTypeIter = allMoleculeTypes.begin(); molTypeIter != allMoleculeTypes.end(); molTypeIter++ ) {
		(*molTypeIter)->prepareForSimulation();
	}
	dropDeferredFiringPropensityUpdates();


	//cout<<"here 7..."<<endl;

	//add all the molecules to the appropriate observables
	//NOT NECESSARY - molecules are added to observables when they are prepared
	//for(obsIter=obsToOutput.begin(); obsIter != obsToOutput.end(); obsIter++)
	//	(*obsIter)->clear();
	//for(molTypeIter = allMoleculeTypes.begin(); molTypeIter != allMoleculeTypes.end(); molTypeIter++ ) {
  	//	(*molTypeIter)->addAllToObservables();
  	//}

  	//Add the complexes to Species observables
  	int match = 0;
  	for(obsIter = speciesObservables.begin(); obsIter != speciesObservables.end(); obsIter++)
  	  	(*obsIter)->clear();

  	// NETGEN -- this bit replaces the commented block below
  	Complex * complex;
  	allComplexes.resetComplexIter();
  	while(  (complex = allComplexes.nextComplex()) )
  	{
  		if( complex->isAlive() && !complex->isSequestered() )
  		{
  			for(obsIter = speciesObservables.begin(); obsIter != speciesObservables.end(); obsIter++)
  			{
  				match = (*obsIter)->isObservable( complex );
  				for (int k=0; k<match; k++) (*obsIter)->straightAdd();
  			}
  		}
  	}
  	/*
  	for(complexIter = allComplexes.allComplexes.begin(); complexIter != allComplexes.end(); complexIter++) {
  		if((*complexIter)->isAlive()) {
  			for(obsIter = speciesObservables.begin(); obsIter != speciesObservables.end(); obsIter++) {
  				match = (*obsIter)->isObservable((*complexIter));
  				for(int k=0; k<match; k++) (*obsIter)->straightAdd();
  			}
  		}
  	}
  	*/

  	//cout<<"here 8..."<<endl;




	//cout<<"here 9..."<<endl;





  	//if(BASIC_MESSAGE) cout<<"preparing the system...\n";
  	//printIndexAndNames();


//  if(go!=NULL)
// 	{
//  		go->writeGroupKeyFile();
// 		go->writeOutputFileHeader();
// 	}



	//finally, create the next reaction selector

	//this->selector = new LogClassSelector(allReactions);

	filteredNonlinearReactions.clear();
	for (ReactionClass *rxn : allReactions) {
		if (rxn != nullptr &&
		    (rxn->requiresFilteredReactantCounts() ||
		     rxn->usesDynamicCompartmentVolumeScaling())) {
			filteredNonlinearReactions.push_back(rxn);
		}
	}

	this->evaluateAllLocalFunctions();
	this->resetGlobalLocalFunctionRefresh();  // bngsim
	this->refusePendingNegativeRateFactors();

	// Collect reactions whose propensity depends on per-complex reactant counts
	// so distant complex splits/joins can refresh them (#116 part 1).
	complexCountDependentReactions.clear();
	for (rxnIter = allReactions.begin(); rxnIter != allReactions.end(); ++rxnIter) {
		if ((*rxnIter)->hasContextPerComplexReactant()) {
			complexCountDependentReactions.push_back(*rxnIter);
		}
	}

	if (hasExpressionDelays_) {
		initDelayHistory();
	}

  	recompute_A_tot();


	// AS2023 - We have prepared for simulation, if we are 
	// tracking reactions, we should setup the JSON
	if (this->getReactionTrackingStatus()) {
		// start the JSON and write some info about the simulation
		this->getReactionFileStream() <<
		  "{" << endl <<
		  "  \"simulation\": {" << endl <<
		  "    \"info\": {" << endl <<
		  "      \"name\": \"" << this->getName() << "\"," << endl <<
		  "      \"global_molecule_limit\": " << to_string(this->getGlobalMoleculeLimit()) << "," << endl <<
		//   "      \"obs_count\": \"" << to_string(this->getMolObsCount()) << "\"," << endl <<
		  "      \"number_of_molecule_types\": " << to_string(this->getNumOfMoleculeTypes()) << "," << endl <<
		  "      \"number_of_molecules\": " << to_string(this->getNumOfMolecules()) << endl <<
		  "    }," << endl <<
		  "    \"molecule_types\": [" << endl;
		
		// prepare all molecule types
		for(unsigned int mt=0; mt<allMoleculeTypes.size(); mt++) {
		    this->getReactionFileStream() <<
				"      {" << endl <<
				"        \"name\": \"" + allMoleculeTypes.at(mt)->getName() + "\"," << endl <<
				"        \"typeID\": " + to_string(allMoleculeTypes.at(mt)->getTypeID()) + ",\n" <<
				"        \"components\": [";
			//deal with components
			for (int mtci=0; mtci<allMoleculeTypes.at(mt)->getNumOfComponents(); mtci++) {
				// we enter every component and a list of states
				this->getReactionFileStream() << "\"" <<
					  allMoleculeTypes.at(mt)->getComponentName(mtci) << "\"";
				// deal with commas
				if (mtci!=allMoleculeTypes.at(mt)->getNumOfComponents()-1) {
					this->getReactionFileStream() << ",";
				}
			}
			//close components and start component states
			this->getReactionFileStream() << "],\n        \"componentStates\": [";
			//deal with components
			vector < vector < string > > comp_states = allMoleculeTypes.at(mt)->getPossibleCompStates();
			for (int mtci=0; mtci<allMoleculeTypes.at(mt)->getNumOfComponents(); mtci++) {
				// we enter every component and a list of states
				this->getReactionFileStream() << "[";
				for (unsigned int mtcpsi=0; mtcpsi<comp_states[mtci].size(); mtcpsi++) {
					this->getReactionFileStream() << "\"" << comp_states[mtci][mtcpsi];
					// deal with commas
					if (mtcpsi!=comp_states[mtci].size()-1) {
						this->getReactionFileStream() << "\",";
					} else {
						this->getReactionFileStream() << "\"";
					}
				}
				// deal with commas
				if (mtci!=allMoleculeTypes.at(mt)->getNumOfComponents()-1) {
					this->getReactionFileStream() << "],";
				} else {
					this->getReactionFileStream() << "]";
				}
			}
			//close component states
			this->getReactionFileStream() << "]\n      }";
			// deal with commas
			if (mt!=allMoleculeTypes.size()-1) {
				this->getReactionFileStream() << ",\n";
			} else {
				this->getReactionFileStream() << "\n";
			}
		}
		// close molecule types
		this->getReactionFileStream() <<
		  	"    ]," << endl;
		
		this->getReactionFileStream() << this->getSpeciesLog();
		
		// close initial state and open firings for later
		this->getReactionFileStream() <<
		  "    \"firings\": [" << endl;
	}
}


void System::update_A_tot(ReactionClass *r, double old_a, double new_a)
{
	a_tot = selector->update(r,old_a,new_a);

	//BUILT IN DIRECT SEARCH
	//a_tot-=old_a;
	//a_tot+=new_a;
}

bool System::noteHeldFiringPropensityUpdate(ReactionClass *r)
{
	if (!r->getReadsObservable())
		return false;
	if (r->markDeferredFiringUpdate(deferredFiringUpdateGeneration))
		heldFiringReactions.push_back(r);
	if (r->hasSiblingComplexCounts()) {
		const auto &siblings = r->getPermutationSiblings();
		for (size_t k = 0; k < siblings.size(); ++k) {
			for (ReactionClass *sib : siblings[k]) {
				if (sib != nullptr && sib->getReadsObservable() &&
				    sib->markDeferredFiringUpdate(deferredFiringUpdateGeneration)) {
					heldFiringReactions.push_back(sib);
				}
			}
		}
	}
	return true;
}

void System::beginDeferredFiringPropensityUpdates()
{
	if (!hasObservableDependentReactions)
		return;
	heldFiringReactions.clear();
	++deferredFiringUpdateGeneration;
	deferringFiringPropensityUpdates = true;
}

void System::endDeferredFiringPropensityUpdates()
{
	if (!deferringFiringPropensityUpdates)
		return;
	/* Reset the guard first, so each update below reaches the selector. No
	 * held reaction's rate was computed in the window, so each still holds
	 * the propensity the selector has for it, which updateBatch() reads. */
	deferringFiringPropensityUpdates = false;
	if (!heldFiringReactions.empty())
		a_tot = selector->updateBatch(heldFiringReactions);
	heldFiringReactions.clear();
}

void System::dropDeferredFiringPropensityUpdates()
{
	deferringFiringPropensityUpdates = false;
	heldFiringReactions.clear();
}

bool System::holdsComplexScopedFunctionCarrier(const list<Molecule *> &members) const
{
	for (list<Molecule *>::const_iterator m = members.begin(); m != members.end(); ++m) {
		const unsigned int id = static_cast<unsigned int>((*m)->getMoleculeType()->getTypeID());
		if (id < carriesComplexScopedFunction.size() && carriesComplexScopedFunction[id])
			return true;
	}
	return false;
}

void System::updateComplexCountDependentReactions()
{
	if (complexCountDependentReactions.empty() || selector == 0)
		return;
	for (unsigned int i = 0; i < complexCountDependentReactions.size(); ++i) {
		complexCountDependentReactions[i]->markContextReactantsMayShareComplexes();
	}
	a_tot = selector->updateBatch(complexCountDependentReactions);
}

void System::beginDeferredMembershipPropensityUpdates()
{
	deferredMembershipReactions.clear();
	deferredMembershipOldPropensities.clear();
	deferredCompactPartnerPoolUpdates.clear();
	++deferredMembershipUpdateGeneration;
	deferringMembershipPropensityUpdates = true;
}

void System::deferMembershipPropensityUpdate(ReactionClass *r, double oldA)
{
	if (r != 0 && !holdFiringPropensityUpdate(r) && r->markDeferredMembershipUpdate(
			deferredMembershipUpdateGeneration)) {
		deferredMembershipReactions.push_back(r);
		deferredMembershipOldPropensities.push_back(oldA);
	}
}

void System::deferCompactPartnerPoolUpdate(
		CompactPartnerPool *pool, int oldPoolSize, int newPoolSize)
{
	if (!deferringMembershipPropensityUpdates || pool == 0 ||
			oldPoolSize == newPoolSize || !pool->supportsBatchUpdate())
		return;
	for (vector<DeferredCompactPartnerPoolUpdate>::iterator it =
			deferredCompactPartnerPoolUpdates.begin();
			it != deferredCompactPartnerPoolUpdates.end(); ++it) {
		if (it->pool == pool) {
			it->newPoolSize = newPoolSize;
			return;
		}
	}
	DeferredCompactPartnerPoolUpdate update;
	update.pool = pool;
	update.oldPoolSize = oldPoolSize;
	update.newPoolSize = newPoolSize;
	deferredCompactPartnerPoolUpdates.push_back(update);
}

void System::endDeferredMembershipPropensityUpdates()
{
	if (!deferringMembershipPropensityUpdates)
		return;
	/* Reset the guard before selector work so nested updates follow the normal
	 * immediate path. */
	deferringMembershipPropensityUpdates = false;
	if (selector != 0) {
		a_tot = selector->updateBatch(
			deferredMembershipReactions, deferredMembershipOldPropensities);
		for (vector<DeferredCompactPartnerPoolUpdate>::const_iterator it =
				deferredCompactPartnerPoolUpdates.begin();
				it != deferredCompactPartnerPoolUpdates.end(); ++it) {
			a_tot = selector->updateCompactPartnerPoolBatch(
					it->pool->getRegisteredReactions(), it->oldPoolSize,
					it->newPoolSize, deferredMembershipUpdateGeneration);
		}
	}
	deferredMembershipReactions.clear();
	deferredMembershipOldPropensities.clear();
	deferredCompactPartnerPoolUpdates.clear();
}

void System::updateCompactPartnerPoolBatch(
		CompactPartnerPool *pool, int oldPoolSize, int newPoolSize)
{
	if (selector == 0 || pool == 0 || oldPoolSize == newPoolSize)
		return;
	a_tot = selector->updateCompactPartnerPoolBatch(
			pool->getRegisteredReactions(), oldPoolSize, newPoolSize, 0);
}


double System::recompute_A_tot()
{
	clock_t profileStart = 0;
	if (isProfilingEnabled()) profileStart = clock();
	a_tot = selector->refactorPropensities();
	if (isProfilingEnabled())
		recordProfilePhase("propensity_refactor", clock() - profileStart);
	return a_tot;


//  BUILT IN DIRECT SEARCH
//	//Loop through the reactions and add up the rates
//	a_tot = 0;
//	for(rxnIter = allReactions.begin(); rxnIter != allReactions.end(); rxnIter++ )
//	{
//		a_tot += (*rxnIter)->update_a();
//		if(DEBUG) (*rxnIter)->printDetails();
//	}
//	return a_tot;
}






/* select the next reaction, given a_tot has been calculated */
double System::getNextRxn()
{
	nextReaction = 0;
	clock_t profileStart = 0;
	if (isProfilingEnabled()) profileStart = clock();
	double x = selector->getNextReactionClass(nextReaction);
	if (!std::isfinite(x) || x < 0.0) {
		this->printAllReactions();
		throw std::runtime_error("NFsim failed to select next reaction (invalid propensity residual)");
	}
	// The selector may have summed its total afresh while picking.
	a_tot = selector->getAtot();
	if (isProfilingEnabled())
		recordProfilePhase("reaction_selection", clock() - profileStart);
	return x;


//  BUILT IN DIRECT SEARCH
//	double randNum = NFutil::RANDOM(a_tot);
//
//	double a_sum=0, last_a_sum=0;
//	nextReaction = 0;
//
//	//WARNING - DO NOT USE THE DEFAULT C++ RANDOM NUMBER GENERATOR FOR THIS STEP
//	// - IT INTRODUCES SMALL NUMERICAL ERRORS CAUSING THE ORDER OF RXNS TO
//	//   AFFECT SIMULATION RESULTS
//	for(rxnIter = allReactions.begin(); rxnIter != allReactions.end(); rxnIter++)
//	{
//		a_sum += (*rxnIter)->get_a();
//		if (randNum <= a_sum && nextReaction==0)
//		{
//			nextReaction = (* rxnIter);
//			//cout<<"rNum: "<<randNum<<" last_a: "<<last_a_sum<<" a_sum "<<a_sum<<endl;
//			return (randNum-last_a_sum);
//		}
//		last_a_sum = a_sum;
//	}
//	cerr<<"Error: randNum exceeds a_sum!!!"<<endl;
//	cerr<<"randNum: "<<randNum<<"  a_sum: "<< a_sum<<" running a_tot:"<<a_tot<<endl;
//	return -1;
}


/* main simulation loop */
double System::sim(double duration, long int sampleTimes)
{
	return sim(duration,sampleTimes,true);
}


/* main simulation loop */
double System::sim(double duration, long int sampleTimes, bool verbose)
{
	if (sampleTimes < 0) {
		throw std::invalid_argument("NFsim sampleTimes (n_steps) must be non-negative");
	}
	if (!std::isfinite(duration) || duration < 0.0) {
		throw std::invalid_argument("NFsim simulation duration must be finite and non-negative");
	}
	if (isProfilingEnabled()) resetProfiling();
	System::NULL_EVENT_COUNTER=0;
	cout.setf(ios::scientific);
	cout<<"simulating system for: "<<duration<<" second(s)."<<endl;
	if(verbose) cout<<"\n";

	//First, output the header for the output of this simulation
	//outputAllObservableNames();
	//this->printAllReactions();


	//////////////////////////////
	clock_t start,finish;
	double time;
	start = clock();
	//////////////////////////////


	//Determine when to sample and print out initial setup
	const double startSimTime = current_time;
	const long int effectiveSampleTimes = sampleTimes > 0 ? sampleTimes : 0;
	double curSampleTime = current_time;
	double lastSampleTime = current_time;
	long int sampleIntervalsWritten = 0;

	//Do this once at the beginning, so that we start on the right page
	// A pending event can come from stepTo() or a preceding sim() call. Keep
	// its absolute time and the RNG stream intact across continuation calls.
	refreshDirtyGlobalLocalFunctions();
	if (!pendingEventValid) recompute_A_tot();
	checkFiniteAtot();

	double delta_t = 0; unsigned long long iteration = 0, stepIteration = 0;
	double end_time = current_time + duration;
	if (!std::isfinite(end_time)) {
		throw std::overflow_error("NFsim simulation end time overflows double precision");
	}
	tryToDump();
	const auto evaluateSystemFunctions = [&]() {
		for (unsigned int i=0; i<globalFunctions.size(); i++) {
			if (globalFunctions.at(i)->getCtrType() == "System" ||
			    globalFunctions.at(i)->getUsesExpressionTime()) {
				FuncFactory::Eval(globalFunctions.at(i)->p);
			}
		}
	};
	const auto restoreEventTime = [&](double eventTime) {
		current_time = eventTime;
		evaluateSystemFunctions();
	};

	// AS2023 - depending on the tracking status we'll need a log string to build
	string logstr;
	bool logged = false;

	const bool readsTimeTables = !timeBreakpoints.empty() || hasContinuousTimeFunctions;
	unsigned long long stagnantTimeSteps = 0;
	unsigned long long subUlpEndSteps = 0;
	static const unsigned long long kMaxConsecutiveStagnantTimeSteps = 1024ULL;
	static const unsigned long long kMaxConsecutiveSubUlpHorizonSteps = 100000ULL;
	// Track elapsed time relative to startSimTime in the homogeneous path so
	// large absolute start times (e.g. t_start=1e8 with small duration=2^-24)
	// retain full double precision instead of rounding dtDraw against startSimTime.
	double elapsed = 0.0;
	double pendingElapsed = pendingEventValid ? (pendingEventTime - startSimTime) : 0.0;
	double curSampleElapsed = curSampleTime - startSimTime;
	while((!readsTimeTables && elapsed < duration) || (readsTimeTables && current_time < end_time))
	{
		const double stepStartTime = current_time;
		const double stepStartElapsed = elapsed;
		//this->printAllObservableCounts(current_time);
		//2: Recompute a_tot for this time
		//cout<<" a_tot was : " << a_tot<<endl;
		//recompute_A_tot();
		//cout<<" a_tot (after recomputing) is : " << a_tot<<endl;

		//3: Select next reaction time (making sure we have something that can react)
		//   dt = -ln(rand) / a_tot;
		//Choose a random number on the OPEN interval (0,1) so that we never
		//have a dt=0 or a dt=infinity
		bool hasPendingEvent = false;
		double nextEventTime = end_time;
		double nextEventElapsed = duration;
		if (readsTimeTables) {
			// A rate law depends on time (either via a time table or an
			// explicit time() expression): integrate the inhomogeneous hazard
			// across breakpoints/panels to the next firing, leaving the clock
			// there or at end_time if nothing fires first.
			const double startTime = current_time;
			hasPendingEvent = advanceTimeTables(end_time);
			nextEventTime = current_time;
			delta_t = nextEventTime - startTime;
			elapsed = current_time - startSimTime;
			nextEventElapsed = elapsed;
		} else {
			if (!pendingEventValid) {
				// Any positive total can fire; a fixed threshold would be a rate in
				// the model's time unit (issue #123).
				a_tot = selector->getCheckedAtot();
				checkFiniteAtot();
				if (a_tot > 0) {
					const double dtDraw = -log(rng_.random_open()) / a_tot;
					pendingElapsed = elapsed + dtDraw;
					pendingEventTime = startSimTime + pendingElapsed;
					pendingEventValid = true;
				} else if (!hasExpressionDelays_ && !hasDelayedRules_) {
					elapsed = duration;
					current_time = end_time;
				}
			}
			hasPendingEvent = pendingEventValid;
			if (hasPendingEvent) {
				delta_t = pendingElapsed - elapsed;
				nextEventElapsed = pendingElapsed;
				nextEventTime = startSimTime + pendingElapsed;
			} else {
				delta_t = 0;
				nextEventElapsed = duration;
				nextEventTime = end_time;
			}
		}
		if (hasExpressionDelays_ || hasDelayedRules_) {
			const double nextKnot = hasExpressionDelays_ ? nextDelayKnotTime(current_time) : std::numeric_limits<double>::infinity();
			const double nextCompletion = hasDelayedRules_ ? nextPendingCompletionTime() : std::numeric_limits<double>::infinity();
			const double nextDet = std::min(nextKnot, nextCompletion);
			if (nextDet <= end_time && (!hasPendingEvent || nextDet <= nextEventTime)) {
				const double detElapsed = nextDet - startSimTime;
				while (curSampleElapsed < detElapsed && curSampleElapsed <= duration) {
					const double savedTime = current_time;
					current_time = curSampleTime;
					evaluateSystemFunctions();
					outputAllObservableCounts(curSampleTime, globalEventCounter);
					current_time = savedTime;
					lastSampleTime = curSampleTime;
					if (sampleIntervalsWritten >= effectiveSampleTimes) {
						curSampleTime = std::numeric_limits<double>::infinity();
						curSampleElapsed = std::numeric_limits<double>::infinity();
						break;
					}
					++sampleIntervalsWritten;
					if (sampleIntervalsWritten >= effectiveSampleTimes) {
						curSampleElapsed = duration;
						curSampleTime = end_time;
					} else {
						const double alpha =
							static_cast<double>(sampleIntervalsWritten) /
							static_cast<double>(effectiveSampleTimes);
						curSampleElapsed = alpha * duration;
						curSampleTime = startSimTime + curSampleElapsed;
					}
				}
				current_time = nextDet;
				elapsed = detElapsed;
				invalidatePendingEvent();
				bool stateChanged = false;
				if (hasDelayedRules_) {
					stateChanged = processPendingCompletionsAt(current_time);
				}
				if (stateChanged && hasExpressionDelays_) {
					recordDelayHistoryIfChanged(current_time);
				}
				const bool knotMoved = hasExpressionDelays_ ? advanceDelayHistoryTo(current_time) : false;
				if (stateChanged) {
					refreshFilteredNonlinearReactions();
				}
				if (knotMoved || (stateChanged && hasContinuousTimeFunctions)) {
					recompute_A_tot();
				}
				continue;
			}
			if (!hasPendingEvent) {
				elapsed = duration;
				current_time = end_time;
			}
		}
		if (hasPendingEvent && (readsTimeTables ? (nextEventTime < end_time) : (nextEventElapsed < duration))) {
			const bool stagnant = readsTimeTables
				? (nextEventTime <= stepStartTime)
				: (nextEventElapsed <= stepStartElapsed);
			if (stagnant) {
				if (++stagnantTimeSteps >= kMaxConsecutiveStagnantTimeSteps) {
					throw std::runtime_error(
						"NFsim floating-point time stagnation: waiting time underflows current_time ULP");
				}
			} else {
				stagnantTimeSteps = 0;
			}
			const double refHorizon = readsTimeTables ? end_time : duration;
			if (delta_t >= 0.0 && (refHorizon - delta_t == refHorizon)) {
				if (++subUlpEndSteps >= kMaxConsecutiveSubUlpHorizonSteps) {
					throw std::runtime_error(
						"NFsim floating-point time stagnation: waiting time is below double precision relative to simulation horizon");
				}
			} else {
				subUlpEndSteps = 0;
			}
		}
		if(DEBUG) cout<<"   Determine dt : " << delta_t << endl;


		//Report everything up until the next step if we have to
		if(DEBUG) cout<<"  Current Sample Time: "<<curSampleTime<<endl;
		const bool reachedSample = readsTimeTables
			? (nextEventTime >= curSampleTime)
			: (nextEventElapsed >= curSampleElapsed);
		if(reachedSample)
		{
			const double eventTime = current_time;
			while(readsTimeTables ? (nextEventTime >= curSampleTime) : (nextEventElapsed >= curSampleElapsed))
			{
				if(readsTimeTables ? (curSampleTime > end_time) : (curSampleElapsed > duration)) break;
				current_time = curSampleTime;
				try {
					// Re-evaluate global functions depending on time so that they are accurate
					// for the output log
					evaluateSystemFunctions();
					outputAllObservableCounts(curSampleTime,globalEventCounter);
				} catch (...) {
					try {
						restoreEventTime(eventTime);
					} catch (...) {
						// Preserve the original output exception if cache restoration also fails.
					}
					throw;
				}
				current_time = eventTime;
				lastSampleTime = curSampleTime;
				//outputGroupData(curSampleTime);
				if (sampleIntervalsWritten >= effectiveSampleTimes) {
					curSampleTime = std::numeric_limits<double>::infinity();
					curSampleElapsed = std::numeric_limits<double>::infinity();
					break;
				}
				++sampleIntervalsWritten;
				if (sampleIntervalsWritten >= effectiveSampleTimes) {
					curSampleElapsed = duration;
					curSampleTime = end_time;
				} else {
					const double alpha =
						static_cast<double>(sampleIntervalsWritten) /
						static_cast<double>(effectiveSampleTimes);
					curSampleElapsed = alpha * duration;
					curSampleTime = startSimTime + curSampleElapsed;
				}
			}
			// Output evaluation temporarily advances the clock. Restore system
			// functions to the event-time state before recomputing propensities,
			// so an output checkpoint cannot change event selection or its wait.
			restoreEventTime(eventTime);
			if(verbose) {
			cout << "Sim time: " << lastSampleTime;
			current_cpu_time = ((double) (clock() - start) / (double) CLOCKS_PER_SEC);
			cout << "\tCPU time (total): "
					<< current_cpu_time
					<< "s";
			cout << "\t events (step): " << stepIteration << endl;
			}
			stepIteration=0;
			recompute_A_tot();
			if ( max_cpu_time > 0 && current_cpu_time > max_cpu_time) {
				cout << "Max CPU time (" << max_cpu_time << ") reached, quitting." << endl;
				break;
			}
		}
		if (!hasPendingEvent) break;

		// Match stepTo(): an event at the requested endpoint belongs to the
		// next continuation interval. Keep its pending wait for that call.
		if (!readsTimeTables && pendingElapsed >= duration) {
			elapsed = duration;
			current_time = end_time;
			break;
		}

		//cout<<"delta_t: " <<delta_t<<" atot: "<<a_tot<<endl;

		// Debug tracing is intentionally compile-time gated to avoid hot-loop I/O.
		if(DEBUG && verbose && iteration < 5) {
			cout << "=== SIM STEP DEBUG (iteration " << iteration << ") ===" << endl;
			cout << "a_tot = " << a_tot << endl;
			cout << "delta_t = " << delta_t << endl;
			cout << "Selecting reaction..." << endl;
		}

		//cout<<getObservableByName("Lig_free")->getCount()<<"/"<<getObservableByName("Lig_tot")->getCount()<<endl;
		//4: Select next reaction class based on smallest j,
		//   such that sum of a_j over all j >= r2*a_tot
		double randElement = getNextRxn();
		if (nextReaction == 0) {
			// The pick found nothing to fire: the total the waiting time was
			// drawn from was left over from rounding.  Let the time pass as a
			// null event and draw again from the selector's new total.
			elapsed = nextEventElapsed;
			current_time = nextEventTime;
			invalidatePendingEvent();
			continue;
		}
		
		if(DEBUG && verbose && iteration < 5) {
			cout << "Selected: " << (nextReaction ? nextReaction->getName() : "NULL") << endl;
		}
		//cout<<endl<<endl<<endl<<"-----------------------------------------------"<<endl;

		//cout<<"Fire: "<<nextReaction->getName()<<" at time "<< current_time<<endl;
		//Output selected reaction for debugging
		//cout<<"\nFiring: "<< endl;
		//nextReaction->printFullDetails();
		//cout<<endl<<endl;

		//Increment time
		iteration++; stepIteration++;
		if(iteration % 10000 == 0) {
			if(verbose) cout << "Iteration: " << iteration << " Time: " << current_time << " a_tot: " << a_tot << endl;
		}
		globalEventCounter++;
		elapsed = nextEventElapsed;
		current_time = nextEventTime;

		// Recompute all propensities at each step to ensure time-dependent functions are updated correctly
		if (hasTimeDependentFunctions && !readsTimeTables) {
			for(unsigned int r=0; r<allReactions.size(); r++) {
				allReactions.at(r)->update_a();
			}
			recompute_A_tot();
		}

		// AS2023 - if we got to here, we have a new event we haven't logged yet
		logged = false;
//		this->printAllReactions();
//		cout << "Current reaction: " << "\n";
//		nextReaction->printDetails();
//		this->getMoleculeType(2)->getMolecule(0)->printDetails();
		// AS2023 - if we are tracking events, this needs to be dealt with here
		if (this->getReactionTrackingStatus()) {
			if(DEBUG && verbose && iteration < 5) {
				cout << "Calling fire() with tracking..." << endl;
			}
			// AS2023 - getting the log for the event
			logstr += nextReaction->fire(randElement, true);
			if(DEBUG && verbose && iteration < 5) {
				cout << "Fire with tracking returned" << endl;
			}
			// AS2023 - only write if we have a positive value for
			// buffer size in events
			if (this->getLogBufferSize()>0) {
				// AS2023 - write if we have enough events stored in buffer
				if ( (globalEventCounter % this->getLogBufferSize()) == 0) {
					this->getReactionFileStream() << logstr;
					// AS2023 - empty out the buffer
					logstr = "";
					logged = true;
				}
			}
			
		} else {
			if(DEBUG && verbose && iteration < 5) {
				cout << "Calling fire()..." << endl;
			}
if (NFcore::shadowOn()) { NFcore::shadowEvent++; cout << "@EVT " << NFcore::shadowEvent << " " << nextReaction->getRxnId() << " " << nextReaction->getName() << endl; }
nextReaction->fire(randElement);
			if(DEBUG && verbose && iteration < 5) {
				cout << "Fire returned" << endl;
			}
		}
		invalidatePendingEvent();

		if (hasExpressionDelays_) {
			recordDelayHistoryIfChanged(current_time);
		}

		// Fixed species are replenished inside ReactionClass::fire() while
		// deferred propensity updates are held (#167).
		refreshFilteredNonlinearReactions();
		if (hasContinuousTimeFunctions) {
			recompute_A_tot();
		}

		tryToDump();

	}
	if (effectiveSampleTimes > 0 && duration > 0.0 && curSampleTime <= end_time) {
		const double eventTime = current_time;
		current_time = curSampleTime;
		try {
			// Evaluate time-dependent output functions at the row's timestamp.
			evaluateSystemFunctions();
			outputAllObservableCounts(curSampleTime,globalEventCounter);
		} catch (...) {
			try {
				restoreEventTime(eventTime);
			} catch (...) {
				// Preserve the original output exception if cache restoration also fails.
			}
			throw;
		}
		restoreEventTime(eventTime);
	}
	// AS2023 - if we missed a firing log, write what we have
	if (!logged) {
		this->getReactionFileStream() << logstr;
		logstr = "";
	}
	// Write list of molecule_types and reactions along with reaction firing counts
	if (this->outputMoleculeTypesFile) {
		outputAllMoleculeTypes();
	}
	if (this->outputRxnFiringCountsFile) {
		outputAllRxnFiringCounts();
	}

	finish = clock();
    time = (double(finish)-double(start))/CLOCKS_PER_SEC;
    if(verbose) cout<<"\n";
    cout<<"   You just simulated "<< iteration <<" reactions in "<< time << "s\n";
    cout<<"   ( "<<((double)iteration)/time<<" reactions/sec, ";
    cout<<(time/((double)iteration))<<" CPU seconds/event )"<< endl;
    cout<<"   Null events: "<< System::NULL_EVENT_COUNTER;
    cout<<"   ("<<(time)/((double)iteration-(double)System::NULL_EVENT_COUNTER)<<" CPU seconds/non-null event )"<< endl;

	// AS2023 - if we were tracking reactions, we should close the 
	// JSON file. We close the firing array, then the simulation 
	// level and finally the top level
	if (this->getReactionTrackingStatus()) {
		this->getReactionFileStream() <<
		"\n    ]" << endl <<
        "  }" << endl <<
		"}" << endl;
	}
	cout.unsetf(ios::scientific);
	return current_time;
}

/* Tables indexed by time (#142).  A table changes its value at its
 * breakpoints whether or not anything fires, so a waiting time drawn from the
 * propensities before a breakpoint is no draw for the time after it.  The loops
 * below call advanceTimeTables() when a rate law reads such a table. */

double System::nextTimeBreakpoint(double t) const
{
	vector<double>::const_iterator it =
		std::upper_bound(timeBreakpoints.begin(), timeBreakpoints.end(), t);
	double nextBreak = it == timeBreakpoints.end()
		? std::numeric_limits<double>::infinity()
		: *it;
	if (hasExpressionDelays_) {
		nextBreak = std::min(nextBreak, nextDelayKnotTime(t));
	}
	if (hasDelayedRules_) {
		nextBreak = std::min(nextBreak, nextPendingCompletionTime());
	}
	return nextBreak;
}

namespace {

const int panelNodes = 5;

double panelNode(int q)
{
	static const double off = 0.5 * std::sqrt(3.0 / 7.0);
	static const double node[panelNodes] = { 0.0, 0.5 - off, 0.5, 0.5 + off, 1.0 };
	return node[q];
}

double lobatto(const double *v)
{
	return (v[0] + v[4]) / 20.0 + (v[1] + v[3]) * 49.0 / 180.0 + v[2] * 16.0 / 45.0;
}

double simpson(const double *v)
{
	return (v[0] + 4.0 * v[2] + v[4]) / 6.0;
}

void fitQuartic(const double *v, double *c)
{
	double d[panelNodes];
	for (int i = 0; i < panelNodes; i++) d[i] = v[i];
	for (int k = 1; k < panelNodes; k++)
		for (int i = panelNodes - 1; i >= k; i--)
			d[i] = (d[i] - d[i-1]) / (panelNode(i) - panelNode(i-k));
	for (int j = 0; j < panelNodes; j++) c[j] = 0.0;
	c[0] = d[panelNodes-1];
	for (int k = panelNodes - 2; k >= 0; k--) {
		for (int j = panelNodes - 1; j >= 1; j--) c[j] = c[j-1] - panelNode(k) * c[j];
		c[0] = d[k] - panelNode(k) * c[0];
	}
}

double quarticValue(const double *c, double th)
{
	double acc = 0.0;
	for (int k = panelNodes - 1; k >= 0; k--) acc = acc * th + c[k];
	return acc;
}

double quarticIntegral(const double *c, double th)
{
	double acc = 0.0;
	for (int k = panelNodes - 1; k >= 0; k--) acc = acc * th + c[k] / (k + 1);
	return th * acc;
}

} // namespace

double System::timeTablePanelCap(double t, double nextBreak) const
{
	double cap = std::numeric_limits<double>::infinity();
	for (size_t i = 0; i < linearTimeRamps.size(); i++) {
		if (linearTimeRamps[i].first <= t && nextBreak <= linearTimeRamps[i].second)
			cap = std::min(cap, (linearTimeRamps[i].second - linearTimeRamps[i].first) / 1000.0);
	}
	return cap;
}

double System::timeTablePropensityAt(double t)
{
	current_time = t;
	return recompute_A_tot();
}

double System::nextTimeTableFiring(double &hazardLeft, double tLim, double readEnd, double hmax)
{
	const double rtol = 1e-6;
	const double atol = 1e-7;
	const int maxFloorPanels = 100;
	const long maxTinyPanels = 1000000;

	double t = current_time;
	double hazard = 0.0;
	double h = timeTablePanel > 0.0 ? std::min(timeTablePanel, hmax) : hmax;
	int floorPanels = 0;
	long tinyPanels = 0;
	double av[panelNodes];
	double c[panelNodes];
	av[0] = a_tot;
	if (!std::isfinite(av[0])) {
		throw std::runtime_error("NFsim encountered non-finite time-dependent propensity");
	}
	while (t < tLim) {
		const double hmin = 64.0 * std::numeric_limits<double>::epsilon() * std::max(1.0, std::fabs(t));
		h = std::max(h, hmin);
		double hh, s1, hNext;
		while (true) {
			const bool toLim = h >= tLim - t;
			s1 = toLim ? tLim : t + h;
			hh = s1 - t;
			bool allFinite = std::isfinite(av[0]);
			for (int q = 1; q < panelNodes - 1; q++) {
				av[q] = timeTablePropensityAt(std::min(t + panelNode(q) * hh, readEnd));
				allFinite = allFinite && std::isfinite(av[q]);
			}
			av[panelNodes-1] = timeTablePropensityAt(std::min(s1, readEnd));
			allFinite = allFinite && std::isfinite(av[panelNodes-1]);
			const double lob = hh * lobatto(av);
			double err = std::fabs(lob - hh * simpson(av)) / 16.0 / (atol + rtol * std::fabs(lob));
			const bool finite = allFinite && std::isfinite(lob) && std::isfinite(err) && err <= 1e10;
			if (!finite) err = 1e10;
			const double fac = err > 0.0 ? std::min(5.0, std::max(0.2, 0.9 * std::pow(err, -0.2))) : 5.0;
			const bool atFloor = hh <= hmin && finite;
			if (err <= 1.0 || (atFloor && floorPanels < maxFloorPanels)) {
				floorPanels = err <= 1.0 ? 0 : floorPanels + 1;
				hNext = std::min(hmax, toLim ? std::max(h, hh * fac) : hh * fac);
				break;
			}
			if (hh <= hmin) {
				std::ostringstream msg;
				msg << std::setprecision(17) << "Time-dependent rate law cannot be integrated past t="
				    << t << ": ";
				if (finite) msg << maxFloorPanels << " panels in a row of length " << hmin << " failed the error test";
				else msg << "its propensity is not finite within " << hmin << " of there";
				msg << ", so the rate is singular there.";
				throw std::runtime_error(msg.str());
			}
			h = std::max(hh * fac, hmin);
		}
		if (hh <= 2.0 * hmin && hh < tLim - t) {
			if (++tinyPanels > maxTinyPanels) {
				std::ostringstream msg;
				msg << std::setprecision(17) << "Time-dependent rate law makes no headway at t="
				    << t << ": " << maxTinyPanels << " panels in a row shorter than " << 2.0 * hmin
				    << ", so the rate is singular there.";
				throw std::runtime_error(msg.str());
			}
		} else {
			tinyPanels = 0;
		}

		fitQuartic(av, c);
		const double span = hh * quarticIntegral(c, 1.0);
		if (hazard + span >= hazardLeft) {
			const double need = hazardLeft - hazard;
			double lo = 0.0, hi = 1.0;
			double th = need / span;
			if (!(th > lo && th < hi)) th = 0.5;
			double thFire = hi;
			for (int it = 0; it < 100; it++) {
				const double g = hh * quarticIntegral(c, th) - need;
				if (std::fabs(g) <= 1e-15 * std::max(1.0, hazardLeft)) { thFire = th; break; }
				if (g > 0.0) hi = th; else lo = th;
				thFire = hi;
				if (hi - lo <= 1e-15) break;
				const double dg = hh * quarticValue(c, th);
				if (dg > 0.0 && std::fabs(g) <= 1e-14 * dg) { thFire = th; break; }
				double nt = dg > 0.0 ? th - g / dg : 0.5 * (lo + hi);
				if (!(nt > lo && nt < hi)) nt = 0.5 * (lo + hi);
				th = nt;
			}
			const double tau = thFire >= 1.0 ? s1 : t + thFire * hh;
			timeTablePropensityAt(std::min(tau, readEnd));
			current_time = tau;
			hazardLeft = 0.0;
			timeTablePanel = hNext;
			return tau;
		}
		hazard += span;
		t = s1;
		av[0] = av[panelNodes-1];
		h = hNext;
	}
	current_time = tLim;
	hazardLeft -= hazard;
	timeTablePanel = h;
	return std::numeric_limits<double>::infinity();
}

void System::refreshFilteredNonlinearReactions()
{
	if (filteredNonlinearReactions.empty()) return;
	for (ReactionClass *rxn : filteredNonlinearReactions) {
		double old_a = rxn->get_a();
		double new_a = rxn->update_a();
		update_A_tot(rxn, old_a, new_a);
	}
}

bool System::advanceTimeTables(double tStop)
{
	const double inf = std::numeric_limits<double>::infinity();
	const double totalSpan = std::isfinite(tStop) ? (tStop - current_time) : inf;
	while (current_time < tStop) {
		const double nextBreak = nextTimeBreakpoint(current_time);
		double panelCap = timeTablePanelCap(current_time, nextBreak);
		if (hasContinuousTimeFunctions && !(panelCap < inf)) {
			const double hmin = 64.0 * std::numeric_limits<double>::epsilon() * std::max(1.0, std::fabs(current_time));
			const double refSpan = std::isfinite(totalSpan) && totalSpan > 0.0
				? totalSpan
				: (nextBreak < inf ? (nextBreak - current_time) : 1.0);
			panelCap = std::max(refSpan / 200.0, hmin);
		}
		if (panelCap < inf) {
			a_tot = selector->getCheckedAtot();
			checkFiniteAtot();
			if (!pendingEventValid) {
				pendingEventHazard = -log(rng_.random_open());
				pendingEventValid = true;
			}
			const double segEnd = std::min(nextBreak, tStop);
			const double readEnd = segEnd == nextBreak ? std::nextafter(segEnd, -inf) : segEnd;
			if (nextTimeTableFiring(pendingEventHazard, segEnd, readEnd, panelCap) > segEnd) {
				if (segEnd == nextBreak) {
					invalidatePendingEvent();
					timeTablePanel = 0.0;
					bool stateChanged = false;
					if (hasDelayedRules_) {
						stateChanged = processPendingCompletionsAt(current_time);
					}
					if (stateChanged && hasExpressionDelays_) {
						recordDelayHistoryIfChanged(current_time);
					}
					if (hasExpressionDelays_) {
						advanceDelayHistoryTo(current_time);
					}
					if (stateChanged) {
						refreshFilteredNonlinearReactions();
					}
					recompute_A_tot();
				}
				continue;
			}
			invalidatePendingEvent();
			if (!std::isfinite(a_tot)) {
				throw std::runtime_error("NFsim encountered non-finite total propensity");
			}
			if (!(a_tot > 0.0)) continue;
			return true;
		}

		if (!pendingEventValid) {
			a_tot = selector->getCheckedAtot();
			checkFiniteAtot();
			if (a_tot > 0) {
				pendingEventTime = current_time + (-log(rng_.random_open()) / a_tot);
				pendingEventValid = true;
			} else if (nextBreak <= tStop && nextBreak < inf) {
				current_time = nextBreak;
				bool stateChanged = false;
				if (hasDelayedRules_) {
					stateChanged = processPendingCompletionsAt(current_time);
				}
				if (stateChanged && hasExpressionDelays_) {
					recordDelayHistoryIfChanged(current_time);
				}
				if (hasExpressionDelays_) {
					advanceDelayHistoryTo(current_time);
				}
				if (stateChanged) {
					refreshFilteredNonlinearReactions();
				}
				recompute_A_tot();
				continue;
			} else {
				if (tStop < inf) current_time = tStop;
				return false;
			}
		}
		if (pendingEventTime >= nextBreak && nextBreak <= tStop) {
			current_time = nextBreak;
			invalidatePendingEvent();
			bool stateChanged = false;
			if (hasDelayedRules_) {
				stateChanged = processPendingCompletionsAt(current_time);
			}
			if (stateChanged && hasExpressionDelays_) {
				recordDelayHistoryIfChanged(current_time);
			}
			if (hasExpressionDelays_) {
				advanceDelayHistoryTo(current_time);
			}
			if (stateChanged) {
				refreshFilteredNonlinearReactions();
			}
			recompute_A_tot();
			continue;
		}
		if (pendingEventTime >= tStop) {
			current_time = tStop;
			return false;
		}
		current_time = pendingEventTime;
		invalidatePendingEvent();
		return true;
	}
	return false;
}

double System::stepTo(double stoppingTime)
{
	refreshDirtyGlobalLocalFunctions();
	if(!timeBreakpoints.empty() || hasContinuousTimeFunctions) {
		// A rate law depends on time: evaluate at the clock and integrate the
		// inhomogeneous hazard across breakpoints and panels.
		recompute_A_tot();
		while(advanceTimeTables(stoppingTime)) {
			double randElement = getNextRxn();
			if(nextReaction == NULL) continue;
			globalEventCounter++;
			if (NFcore::shadowOn()) { NFcore::shadowEvent++; cout << "@EVT " << NFcore::shadowEvent << " " << nextReaction->getRxnId() << " " << nextReaction->getName() << endl; }
			nextReaction->fire(randElement);
			if (hasExpressionDelays_) {
				recordDelayHistoryIfChanged(current_time);
			}
			refreshFilteredNonlinearReactions();
			recompute_A_tot();
		}
		current_time = stoppingTime;
		return current_time;
	}
	unsigned long long stagnantTimeSteps = 0;
	unsigned long long subUlpEndSteps = 0;
	static const unsigned long long kMaxConsecutiveStagnantTimeSteps = 1024ULL;
	static const unsigned long long kMaxConsecutiveSubUlpHorizonSteps = 100000ULL;
	while(current_time < stoppingTime)
	{
		const double stepStartTime = current_time;
		if(!pendingEventValid) {
			// Preserve the pending waiting-time draw across output intervals so
			// repeated stepTo() calls consume the same RNG stream as sim().
			a_tot = selector->getCheckedAtot();
			checkFiniteAtot();
			if(a_tot > 0) {
				pendingEventTime =
					current_time + (-log(rng_.random_open()) / a_tot);
				pendingEventValid = true;
			} else if (!hasExpressionDelays_ && !hasDelayedRules_) {
				current_time = stoppingTime;
				cout << "Total propensity is zero, no further rxns can fire in this step." << endl;
				break;
			}
		}

		if (hasExpressionDelays_ || hasDelayedRules_) {
			const double nextKnot = hasExpressionDelays_ ? nextDelayKnotTime(current_time) : std::numeric_limits<double>::infinity();
			const double nextCompletion = hasDelayedRules_ ? nextPendingCompletionTime() : std::numeric_limits<double>::infinity();
			const double nextDet = std::min(nextKnot, nextCompletion);
			if (nextDet <= stoppingTime && (!pendingEventValid || nextDet <= pendingEventTime)) {
				current_time = nextDet;
				invalidatePendingEvent();
				bool stateChanged = false;
				if (hasDelayedRules_) {
					stateChanged = processPendingCompletionsAt(current_time);
				}
				if (stateChanged && hasExpressionDelays_) {
					recordDelayHistoryIfChanged(current_time);
				}
				const bool knotMoved = hasExpressionDelays_ ? advanceDelayHistoryTo(current_time) : false;
				if (stateChanged) {
					refreshFilteredNonlinearReactions();
				}
				if (knotMoved || (stateChanged && hasContinuousTimeFunctions)) {
					recompute_A_tot();
				}
				continue;
			}
			if (!pendingEventValid) {
				current_time = stoppingTime;
				break;
			}
		}

		// Check if we've reached stopping time
		if(pendingEventTime >= stoppingTime) {
			break;
		}

		const double stepDt = pendingEventTime - stepStartTime;
		if (pendingEventTime <= stepStartTime) {
			if (++stagnantTimeSteps >= kMaxConsecutiveStagnantTimeSteps) {
				throw std::runtime_error(
					"NFsim floating-point time stagnation: waiting time underflows current_time ULP");
			}
		} else {
			stagnantTimeSteps = 0;
		}
		if (stepDt >= 0.0 && (stoppingTime - stepDt == stoppingTime)) {
			if (++subUlpEndSteps >= kMaxConsecutiveSubUlpHorizonSteps) {
				throw std::runtime_error(
					"NFsim floating-point time stagnation: waiting time is below double precision relative to simulation horizon");
			}
		} else {
			subUlpEndSteps = 0;
		}

		// Select and fire the next reaction
		double randElement = getNextRxn();
		if(nextReaction == NULL) {
			invalidatePendingEvent();
			break;
		}

		current_time = pendingEventTime;
		globalEventCounter++;

if (NFcore::shadowOn()) { NFcore::shadowEvent++; cout << "@EVT " << NFcore::shadowEvent << " " << nextReaction->getRxnId() << " " << nextReaction->getName() << endl; }
nextReaction->fire(randElement);
		invalidatePendingEvent();
		if (hasExpressionDelays_) {
			recordDelayHistoryIfChanged(current_time);
		}

		refreshFilteredNonlinearReactions();
		// Recompute all propensities at each step to ensure time-dependent functions are updated correctly
		if (hasTimeDependentFunctions) {
			unsigned int n_rxns = allReactions.size();
			for(unsigned int r=0; r<n_rxns; r++) {
				allReactions.at(r)->update_a();
			}
			recompute_A_tot();
		}
	}

	current_time = stoppingTime;
	return current_time;
}


void System::singleStep()
{
	invalidatePendingEvent();
	cout<<"  -System is at time: "<<this->current_time<<endl;
	double delta_t = 0;

	refreshDirtyGlobalLocalFunctions();
	recompute_A_tot();
	if (!std::isfinite(a_tot)) {
		throw std::runtime_error("NFsim encountered non-finite total propensity");
	}
	cout<<"  -total propensity (a_total) calculated as: "<<a_tot<<endl;
	double eventTime = current_time;
	if(!timeBreakpoints.empty() || hasContinuousTimeFunctions) {
		const double startTime = current_time;
		if(!advanceTimeTables(std::numeric_limits<double>::infinity())) {
			cout<<"  -Total propensity is zero, no further rxns can fire."<<endl;
			return;
		}
		eventTime = current_time;
		delta_t = eventTime - startTime;
	}
	else if(a_tot>0) {
		delta_t = -log(rng_.random_open()) / a_tot;
		eventTime = current_time + delta_t;
	}
	else
	{
		//Otherwise, we can't react for the rest of this step
		delta_t=0;
		cout<<"  -Total propensity is zero, no further rxns can fire."<<endl;
		return;
	}

	cout<<" -calculated time step is: "<<delta_t<<" seconds";
	double randElement = getNextRxn();
	if(nextReaction == 0) {
		cout<<"  -No reaction can fire."<<endl;
		return;
	}

	//Increment time
	current_time = eventTime;

	cout<<"  -Firing: "<<endl;
	nextReaction->printDetails();;

	//5: Fire Reaction! (takes care of updates to lists and observables)
if (NFcore::shadowOn()) { NFcore::shadowEvent++; cout << "@EVT " << NFcore::shadowEvent << " " << nextReaction->getRxnId() << " " << nextReaction->getName() << endl; }
nextReaction->fire(randElement);
	cout<<"  -System time is now at time: "<<current_time<<endl;

	refreshFilteredNonlinearReactions();

	globalEventCounter++;
}

void System::equilibrate(double duration)
{
	if (!std::isfinite(duration) || duration < 0.0) {
		throw std::invalid_argument("NFsim equilibration duration must be finite and non-negative");
	}
	if (duration == 0.0) return;
	invalidatePendingEvent();
	double startTime = current_time;
	stepTo(startTime + duration);
	current_time = startTime;
	invalidatePendingEvent();
}

void System::equilibrate(double duration, int statusReports)
{
	if (!std::isfinite(duration) || duration < 0.0) {
		throw std::invalid_argument("NFsim equilibration duration must be finite and non-negative");
	}
	if (statusReports < 0) {
		throw std::invalid_argument("NFsim equilibration statusReports must be non-negative");
	}
	if(duration<=0) return;

	if(statusReports<=0) {
		equilibrate(duration);
		return;
	}
	double stepLength = duration / (double)statusReports; double eTime = 0;
	for(int i=0; i<statusReports; i++)
	{
		equilibrate(stepLength);
		eTime+=stepLength;
		cout<<"Equilibration has now elapsed for: "<<eTime<<" seconds."<<endl;
	}

}

void System::addComplexToSpeciesObservables(Complex *c) {
	if (!useComplex || c == NULL) return;
	// Without on-the-fly observables a firing counts nothing either: the
	// counts are made afresh at each output, from the complexes marked here.
	if (!onTheFlyObservables) { c->setSpeciesObsDirty(); return; }
	for (unsigned int i = 0; i < speciesObservables.size(); i++) {
		int matches = speciesObservables[i]->isObservable(c);
		if (matches > 0) speciesObservables[i]->add(matches);
	}
}

void System::removeComplexFromSpeciesObservables(Complex *c) {
	if (!useComplex || c == NULL) return;
	if (!onTheFlyObservables) { c->setSpeciesObsDirty(); return; }
	for (unsigned int i = 0; i < speciesObservables.size(); i++) {
		int matches = speciesObservables[i]->isObservable(c);
		if (matches > 0) speciesObservables[i]->subtract(matches);
	}
}

bool System::replenishFixedSpeciesInFiring() {
	bool updated = false;
	for (unsigned int i = 0; i < allMoleculeTypes.size(); i++) {
		MoleculeType *mt = allMoleculeTypes[i];
		if (!mt->isFixed()) continue;

		const auto &specs = mt->getFixedSpecs();
		const int nComps = mt->getNumOfComponents();
		for (const auto &spec : specs) {
			const int specComps = std::min(nComps, static_cast<int>(spec.componentStates.size()));
			std::vector<std::pair<int, int>> specEqStates;
			for (int c = 0; c < specComps; ++c) {
				if (mt->isEquivalentComponent(c)) {
					specEqStates.emplace_back(
						mt->getEquivalenceClassNumber(c),
						spec.componentStates[static_cast<size_t>(c)]);
				}
			}
			std::sort(specEqStates.begin(), specEqStates.end());

			std::vector<std::pair<int, int>> molEqStates;
			molEqStates.reserve(specEqStates.size());
			auto matchesSpec = [&](Molecule *m) -> bool {
				if (!m->isAlive() || m->isSequestered() || m->getDegree() != 0) return false;
				if (spec.compartment != nullptr && m->getCompartment() != spec.compartment) return false;
				molEqStates.clear();
				for (int c = 0; c < specComps; ++c) {
					if (mt->isEquivalentComponent(c)) {
						molEqStates.emplace_back(
							mt->getEquivalenceClassNumber(c),
							m->getComponentState(c));
					} else if (m->getComponentState(c) != spec.componentStates[static_cast<size_t>(c)]) {
						return false;
					}
				}
				if (!specEqStates.empty()) {
					std::sort(molEqStates.begin(), molEqStates.end());
					if (molEqStates != specEqStates) {
						return false;
					}
				}
				return true;
			};

			const int target = spec.targetCount;

			if (mt->isPopulationType()) {
				Molecule *popMol = nullptr;
				for (int j = 0; j < mt->getMoleculeCount(); j++) {
					Molecule *cand = mt->getMolecule(j);
					if (matchesSpec(cand)) {
						popMol = cand;
						break;
					}
				}
				if (popMol != nullptr) {
					if (popMol->getPopulation() != target) {
						popMol->removeFromObservables();
						if (useComplex && !speciesObservables.empty()) {
							removeComplexFromSpeciesObservables(popMol->getComplex());
						}
						popMol->setPopulation(target);
						popMol->addToObservables();
						mt->updateRxnMembership(popMol);
						if (useComplex && !speciesObservables.empty()) {
							addComplexToSpeciesObservables(popMol->getComplex());
						}
						for (int f = 0; f < mt->getNumOfTypeIFunctions(); f++) {
							LocalFunction *lf = mt->getTypeILocalFunction(f);
							if (lf != 0 && lf->getEvaluateComplexScope()) {
								if (useComplex) lf->evaluateOn(popMol->getComplex());
								else lf->evaluateOn(popMol, LocalFunction::SPECIES);
							}
						}
						updated = true;
					}
				} else if (target > 0) {
					Molecule *fresh = (spec.compartment != nullptr)
						? mt->genDefaultMolecule(spec.compartment)
						: mt->genDefaultMolecule();
					for (int c = 0; c < nComps && c < static_cast<int>(spec.componentStates.size()); ++c) {
						fresh->setComponentState(c, spec.componentStates[static_cast<size_t>(c)]);
					}
					fresh->setPopulation(target);
					if (isUsingComplex()) {
						Complex *complex = fresh->getComplex();
						if (complex != nullptr) {
							complex->unsetCanonical();
						}
					}
					mt->addMoleculeToRunningSystem(fresh);
					if (useComplex) addComplexToSpeciesObservables(fresh->getComplex());
					for (int f = 0; f < mt->getNumOfTypeIFunctions(); f++) {
						LocalFunction *lf = mt->getTypeILocalFunction(f);
						if (lf != 0 && lf->getEvaluateComplexScope()) {
							if (useComplex) lf->evaluateOn(fresh->getComplex());
							else lf->evaluateOn(fresh, LocalFunction::SPECIES);
						}
					}
					updated = true;
				}
				continue;
			}

			int current = 0;
			for (int j = 0; j < mt->getMoleculeCount(); j++) {
				if (matchesSpec(mt->getMolecule(j))) {
					current++;
				}
			}

			// Replenish: create new molecules with exact fixed component states & compartment
			while (current < target) {
				Molecule *fresh = (spec.compartment != nullptr)
					? mt->genDefaultMolecule(spec.compartment)
					: mt->genDefaultMolecule();
				for (int c = 0; c < nComps && c < static_cast<int>(spec.componentStates.size()); ++c) {
					fresh->setComponentState(c, spec.componentStates[static_cast<size_t>(c)]);
				}
				if (isUsingComplex()) {
					Complex *complex = fresh->getComplex();
					if (complex != nullptr) {
						complex->unsetCanonical();
					}
				}
				mt->addMoleculeToRunningSystem(fresh);
				// a free molecule is a complex of its own (#178: guard with useComplex)
				if (useComplex) addComplexToSpeciesObservables(fresh->getComplex());
				// Initialize species-scope Type-I local functions on the new molecule (#175).
				for (int f = 0; f < mt->getNumOfTypeIFunctions(); f++) {
					LocalFunction *lf = mt->getTypeILocalFunction(f);
					if (lf != 0 && lf->getEvaluateComplexScope()) {
						if (useComplex) lf->evaluateOn(fresh->getComplex());
						else lf->evaluateOn(fresh, LocalFunction::SPECIES);
					}
				}
				updated = true;
				current++;
			}

			// Suppress: remove only excess free molecules matching this exact fixed spec
			while (current > target) {
				bool removed = false;
				for (int j = mt->getMoleculeCount() - 1; j >= 0; j--) {
					Molecule *excess = mt->getMolecule(j);
					if (matchesSpec(excess)) {
						if (useComplex) removeComplexFromSpeciesObservables(excess->getComplex());
						mt->removeMoleculeFromRunningSystem(excess);
						removed = true;
						updated = true;
						current--;
						break;
					}
				}
				if (!removed) break;
			}
		}
	}

	if (updated) {
		invalidatePendingEvent();
	}
	return updated;
}

void System::replenishFixedSpecies() {
	bool startedHold = !deferringFiringPropensityUpdates;
	if (startedHold) beginDeferredFiringPropensityUpdates();
	bool updated = replenishFixedSpeciesInFiring();
	if (startedHold) endDeferredFiringPropensityUpdates();

	if (updated) {
		// Replenishment updates observables, so system-observable-dependent
		// local functions must be refreshed before propensities are rebuilt.
		refreshDirtyGlobalLocalFunctions();
		recompute_A_tot();
	}
}


void System::saveConcentrations() {
	if (savedSnapshot == nullptr) {
		savedSnapshot = new SystemSnapshot();
	}
	savedSnapshot->capture(this);
	cout << "Saved current concentrations." << endl;
}

void System::resetConcentrations() {
	if (savedSnapshot == nullptr || !savedSnapshot->isValid()) {
		cerr << "Error: no saved concentrations to reset to." << endl;
		return;
	}
	invalidatePendingEvent();
	savedSnapshot->restore(this);
	cout << "Reset concentrations to saved state." << endl;
}

void System::addConcentration(const string& speciesPattern, int count) {
	if (count < 0) {
		throw std::invalid_argument("addConcentration count must be non-negative");
	}
	invalidatePendingEvent();

	string spec = speciesPattern;
	NFutil::trim(spec);
	if (spec.empty()) {
		throw std::invalid_argument("addConcentration requires a non-empty species pattern");
	}

	Compartment *prefixComp = nullptr;
	if (spec[0] == '@') {
		size_t colonPos = spec.find(':');
		if (colonPos == string::npos) {
			throw std::invalid_argument("Invalid compartment prefix in addConcentration pattern: " + speciesPattern);
		}
		string compName = spec.substr(1, colonPos - 1);
		NFutil::trim(compName);
		prefixComp = getCompartment(compName);
		if (prefixComp == nullptr) {
			throw std::runtime_error("Unknown compartment '" + compName + "' in addConcentration");
		}
		size_t bodyStart = colonPos + 1;
		if (bodyStart < spec.size() && spec[bodyStart] == ':') ++bodyStart;
		spec = spec.substr(bodyStart);
		NFutil::trim(spec);
	}

	// Split complex into molecule tokens by top-level '.' (outside parentheses).
	vector<string> molTokens;
	int depth = 0;
	size_t tokStart = 0;
	for (size_t i = 0; i <= spec.size(); ++i) {
		if (i < spec.size()) {
			if (spec[i] == '(') ++depth;
			else if (spec[i] == ')') --depth;
		}
		if (i == spec.size() || (spec[i] == '.' && depth == 0)) {
			string tok = spec.substr(tokStart, i - tokStart);
			NFutil::trim(tok);
			if (!tok.empty()) molTokens.push_back(tok);
			tokStart = i + 1;
		}
	}
	if (depth != 0 || molTokens.empty()) {
		throw std::invalid_argument("Malformed species pattern in addConcentration: " + speciesPattern);
	}

	struct ParsedSite {
		string compName;
		string stateName;
		string bondLabel;
	};
	struct ParsedMol {
		MoleculeType *mt = nullptr;
		Compartment *comp = nullptr;
		vector<ParsedSite> sites;
	};

	vector<ParsedMol> parsedMols;
	parsedMols.reserve(molTokens.size());
	map<string, vector<pair<size_t, int>>> bondMap;

	for (size_t mi = 0; mi < molTokens.size(); ++mi) {
		string tok = molTokens[mi];
		Compartment *molComp = nullptr;
		size_t parenOpen = tok.find('(');
		size_t parenClose = string::npos;
		string molName;
		string siteBody;

		if (parenOpen != string::npos) {
			parenClose = tok.find(')', parenOpen);
			if (parenClose == string::npos) {
				throw std::invalid_argument("Unclosed '(' in addConcentration pattern: " + speciesPattern);
			}
			molName = tok.substr(0, parenOpen);
			siteBody = tok.substr(parenOpen + 1, parenClose - parenOpen - 1);
			string suffix = tok.substr(parenClose + 1);
			NFutil::trim(suffix);
			if (!suffix.empty()) {
				if (suffix[0] != '@') {
					throw std::invalid_argument("Unexpected suffix '" + suffix + "' in addConcentration pattern: " + speciesPattern);
				}
				string compName = suffix.substr(1);
				NFutil::trim(compName);
				molComp = getCompartment(compName);
				if (molComp == nullptr) {
					throw std::runtime_error("Unknown compartment '" + compName + "' in addConcentration");
				}
			}
		} else {
			size_t atPos = tok.find('@');
			if (atPos != string::npos) {
				molName = tok.substr(0, atPos);
				string compName = tok.substr(atPos + 1);
				NFutil::trim(compName);
				molComp = getCompartment(compName);
				if (molComp == nullptr) {
					throw std::runtime_error("Unknown compartment '" + compName + "' in addConcentration");
				}
			} else {
				molName = tok;
			}
		}
		NFutil::trim(molName);
		MoleculeType *mt = getMoleculeTypeByName(molName);
		if (mt == nullptr) {
			throw std::runtime_error("Unknown MoleculeType '" + molName + "' in addConcentration");
		}

		ParsedMol pm;
		pm.mt = mt;
		pm.comp = molComp != nullptr ? molComp : (prefixComp != nullptr ? prefixComp : getDefaultCompartment());

		if (!siteBody.empty()) {
			size_t sStart = 0;
			for (size_t j = 0; j <= siteBody.size(); ++j) {
				if (j == siteBody.size() || siteBody[j] == ',') {
					string sTok = siteBody.substr(sStart, j - sStart);
					NFutil::trim(sTok);
					sStart = j + 1;
					if (sTok.empty()) continue;

					ParsedSite ps;
					size_t tildePos = sTok.find('~');
					size_t bangPos = sTok.find('!');
					size_t nameEnd = std::min(tildePos, bangPos);
					ps.compName = (nameEnd == string::npos) ? sTok : sTok.substr(0, nameEnd);
					NFutil::trim(ps.compName);
					if (tildePos != string::npos) {
						size_t stEnd = (bangPos != string::npos && bangPos > tildePos) ? bangPos : sTok.size();
						ps.stateName = sTok.substr(tildePos + 1, stEnd - tildePos - 1);
						NFutil::trim(ps.stateName);
					}
					if (bangPos != string::npos) {
						size_t bEnd = (tildePos != string::npos && tildePos > bangPos) ? tildePos : sTok.size();
						ps.bondLabel = sTok.substr(bangPos + 1, bEnd - bangPos - 1);
						NFutil::trim(ps.bondLabel);
						if (ps.bondLabel.empty() || ps.bondLabel == "+" || ps.bondLabel == "?") {
							throw std::invalid_argument("Wildcard or empty bond in addConcentration pattern: " + speciesPattern);
						}
					}
					pm.sites.push_back(std::move(ps));
				}
			}
		}
		parsedMols.push_back(std::move(pm));
	}

	// Resolve component indices, validate states, and pair bond endpoints once.
	struct ResolvedSite {
		int compIdx = -1;
		int stateVal = -1;
		string bondLabel;
	};
	vector<vector<ResolvedSite>> resolvedSites(parsedMols.size());
	for (size_t mi = 0; mi < parsedMols.size(); ++mi) {
		MoleculeType *mt = parsedMols[mi].mt;
		vector<bool> usedComp(static_cast<size_t>(mt->getNumOfComponents()), false);
		for (const auto &ps : parsedMols[mi].sites) {
			int chosenIdx = -1;
			for (int ci = 0; ci < mt->getNumOfComponents(); ++ci) {
				if (usedComp[static_cast<size_t>(ci)]) continue;
				if (mt->getComponentName(ci) == ps.compName ||
				    (mt->isEquivalentComponent(ci) &&
				     mt->getEquivalenceClassComponentNameFromComponentIndex(ci) == ps.compName)) {
					chosenIdx = ci;
					break;
				}
			}
			if (chosenIdx < 0) {
				throw std::runtime_error("Unknown or duplicate component '" + ps.compName +
				                         "' on MoleculeType '" + mt->getName() + "' in addConcentration");
			}
			usedComp[static_cast<size_t>(chosenIdx)] = true;
			ResolvedSite rs;
			rs.compIdx = chosenIdx;
			if (!ps.stateName.empty()) {
				rs.stateVal = mt->getStateValueFromName(chosenIdx, ps.stateName);
				if (rs.stateVal < 0) {
					throw std::runtime_error("Unknown state '" + ps.stateName + "' for component '" +
					                         ps.compName + "' on '" + mt->getName() + "' in addConcentration");
				}
			}
			rs.bondLabel = ps.bondLabel;
			if (!rs.bondLabel.empty()) {
				bondMap[rs.bondLabel].emplace_back(mi, chosenIdx);
			}
			resolvedSites[mi].push_back(std::move(rs));
		}
	}

	vector<pair<pair<size_t, int>, pair<size_t, int>>> bondPairs;
	for (const auto &kv : bondMap) {
		if (kv.second.size() != 2) {
			throw std::invalid_argument("Bond label '!" + kv.first +
			                            "' must connect exactly 2 sites in addConcentration: " + speciesPattern);
		}
		bondPairs.emplace_back(kv.second[0], kv.second[1]);
	}

	bool anyPopulation = false;
	for (const auto &pm : parsedMols) {
		if (pm.mt->isPopulationType()) {
			anyPopulation = true;
			break;
		}
	}
	bool startedHold = !deferringFiringPropensityUpdates;
	if (startedHold) beginDeferredFiringPropensityUpdates();
	if (anyPopulation) {
		if (parsedMols.size() != 1 || !bondPairs.empty()) {
			throw std::invalid_argument(
			    "Population molecule type in addConcentration must be a single unbonded molecule: " +
			    speciesPattern);
		}
		MoleculeType *mt = parsedMols[0].mt;
		Compartment *targetComp = parsedMols[0].comp;
		const int nComps = mt->getNumOfComponents();
		vector<int> targetStates(static_cast<size_t>(nComps));
		for (int c = 0; c < nComps; ++c) {
			targetStates[static_cast<size_t>(c)] = mt->getDefaultComponentState(c);
		}
		for (const auto &rs : resolvedSites[0]) {
			if (rs.stateVal >= 0 && rs.compIdx >= 0 && rs.compIdx < nComps) {
				targetStates[static_cast<size_t>(rs.compIdx)] = rs.stateVal;
			}
		}

		Molecule *popMol = nullptr;
		for (int j = 0; j < mt->getMoleculeCount(); ++j) {
			Molecule *cand = mt->getMolecule(j);
			if (cand == nullptr || !cand->isAlive()) continue;
			if (cand->getCompartment() != targetComp) continue;
			bool statesMatch = true;
			for (int c = 0; c < nComps; ++c) {
				if (cand->getComponentState(c) != targetStates[static_cast<size_t>(c)]) {
					statesMatch = false;
					break;
				}
			}
			if (statesMatch) {
				popMol = cand;
				break;
			}
		}

		if (popMol != nullptr) {
			if (count > 0) {
				popMol->removeFromObservables();
				if (isUsingComplex() && !speciesObservables.empty()) {
					Complex *c = popMol->getComplex();
					if (c != nullptr && c->isAlive()) {
						for (Observable *obs : speciesObservables) {
							int m = obs->isObservable(c);
							if (m > 0) obs->subtract(m);
						}
					}
				}
				popMol->setPopulation(popMol->getPopulation() + count);
				popMol->addToObservables();
				mt->updateRxnMembership(popMol);
				if (isUsingComplex() && !speciesObservables.empty()) {
					Complex *c = popMol->getComplex();
					if (c != nullptr && c->isAlive()) {
						for (Observable *obs : speciesObservables) {
							int m = obs->isObservable(c);
							if (m > 0) obs->add(m);
						}
					}
				}
			}
		} else {
			popMol = mt->genDefaultMolecule(targetComp);
			for (int c = 0; c < nComps; ++c) {
				popMol->setComponentState(c, targetStates[static_cast<size_t>(c)]);
			}
			popMol->setPopulation(count);
			mt->addMoleculeToRunningSystemButDontUpdate(popMol);
			popMol->addToObservables();
			mt->updateRxnMembership(popMol);
			if (isUsingComplex() && !speciesObservables.empty()) {
				Complex *c = popMol->getComplex();
				if (c != nullptr && c->isAlive()) {
					for (Observable *obs : speciesObservables) {
						int m = obs->isObservable(c);
						if (m > 0) obs->add(m);
					}
				}
			}
		}
	} else {
		for (int i = 0; i < count; ++i) {
			vector<Molecule *> created(parsedMols.size(), nullptr);
			for (size_t mi = 0; mi < parsedMols.size(); ++mi) {
				Molecule *mol = parsedMols[mi].mt->genDefaultMolecule(parsedMols[mi].comp);
				for (const auto &rs : resolvedSites[mi]) {
					if (rs.stateVal >= 0) {
						mol->setComponentState(rs.compIdx, rs.stateVal);
					}
				}
				created[mi] = mol;
			}
			for (const auto &bp : bondPairs) {
				Molecule::bind(created[bp.first.first], bp.first.second,
				               created[bp.second.first], bp.second.second);
			}
			for (size_t mi = 0; mi < parsedMols.size(); ++mi) {
				parsedMols[mi].mt->addMoleculeToRunningSystemButDontUpdate(created[mi]);
			}
			for (size_t mi = 0; mi < parsedMols.size(); ++mi) {
				created[mi]->addToObservables();
				parsedMols[mi].mt->updateRxnMembership(created[mi]);
			}
			if (isUsingComplex() && !speciesObservables.empty()) {
				unordered_set<Complex *> seenComplexes;
				for (Molecule *mol : created) {
					Complex *c = mol->getComplex();
					if (c != nullptr && c->isAlive() && seenComplexes.insert(c).second) {
						addComplexToSpeciesObservables(c);
					}
				}
			}
			// Initialize species-scope Type-I local functions on the new molecules (#175).
			for (size_t mi = 0; mi < parsedMols.size(); ++mi) {
				MoleculeType *cmt = parsedMols[mi].mt;
				Molecule *mol = created[mi];
				for (int f = 0; f < cmt->getNumOfTypeIFunctions(); ++f) {
					LocalFunction *lf = cmt->getTypeILocalFunction(f);
					if (lf != 0 && lf->getEvaluateComplexScope()) {
						if (useComplex) lf->evaluateOn(mol->getComplex());
						else lf->evaluateOn(mol, LocalFunction::SPECIES);
					}
				}
			}
		}
	}
	if (startedHold) endDeferredFiringPropensityUpdates();
	invalidatePendingEvent();
	refreshDirtyGlobalLocalFunctions();
	recompute_A_tot();
	cout << "Added " << count << " copies of " << speciesPattern << endl;
}

void System::recalculateAllObservables() {
	for (auto obsIter = obsToOutput.begin(); obsIter != obsToOutput.end(); ++obsIter) {
		(*obsIter)->clear();
	}

	for (auto molTypeIter = allMoleculeTypes.begin(); molTypeIter != allMoleculeTypes.end(); ++molTypeIter) {
		(*molTypeIter)->addAllToObservables();
	}

	int match = 0;
	Complex * complex;
	allComplexes.resetComplexIter();
	while ((complex = allComplexes.nextComplex())) {
		if (complex->isAlive() && !complex->isSequestered()) {
			for (auto obsIter = speciesObservables.begin(); obsIter != speciesObservables.end(); ++obsIter) {
				match = (*obsIter)->isObservable(complex);
				for (int k = 0; k < match; k++) (*obsIter)->straightAdd();
			}
		}
	}
}

void System::updateAllReactionPropensities() {
	invalidatePendingEvent();
	recompute_A_tot();
}

void System::destroyAllMolecules() {
	invalidatePendingEvent();
	// For each MoleculeType, remove all molecules
	for (auto molTypeIter = allMoleculeTypes.begin(); molTypeIter != allMoleculeTypes.end(); ++molTypeIter) {
		(*molTypeIter)->removeAllMolecules();
	}

	// Clear all complexes from the list
	allComplexes.clearAllComplexes();

	// Reset all observable counts
	for (auto obsIter = obsToOutput.begin(); obsIter != obsToOutput.end(); ++obsIter) {
		(*obsIter)->clear();
	}

	for (auto obsIter = speciesObservables.begin(); obsIter != speciesObservables.end(); ++obsIter) {
		(*obsIter)->clear();
	}
}

void System::outputAllObservableNames()
{

	////////////////
	// NOTE!!!  IF YOU CHANGE ANYTHING HERE, BE SURE TO UPDATE BOTH THE GDAT FORMAT AND CSV FORMAT!!!

	if(!useBinaryOutput) {
		if(!csvFormat) {
			outputFileStream<<"#          time";
			//for(molTypeIter = allMoleculeTypes.begin(); molTypeIter != allMoleculeTypes.end(); molTypeIter++ )
			//	(*molTypeIter)->outputObservableNames(outputFileStream);

			int totalSpaces = 16;

			for(obsIter = obsToOutput.begin(); obsIter != obsToOutput.end(); obsIter++) {
				string nm = (*obsIter)->getName();
				int spaces = totalSpaces-nm.length();
				if(spaces<1) { spaces = 1; }
				for(int k=0; k<spaces; k++) {
					outputFileStream<<" ";
				}
				// outputFileStream<<"\t";
				outputFileStream<<nm;;
			}

			if(outputGlobalFunctionValues)
				for( functionIter = globalFunctions.begin(); functionIter != globalFunctions.end(); functionIter++ )
				{
					string nm = (*functionIter)->getNiceName();
					int spaces = totalSpaces-nm.length();
					if(spaces<1) { spaces = 1; }
					for(int k=0; k<spaces; k++) {
						outputFileStream<<" ";
					}
					// outputFileStream<<"\t";
					outputFileStream<<nm;;
				}
			if(outputEventCounter) {
				string nm = "EventCount";
				int spaces = totalSpaces-nm.length();
				if(spaces<1) { spaces = 1; }
				for(int k=0; k<spaces; k++) {
					outputFileStream<<" ";
				}
				// outputFileStream<<"\t";
				outputFileStream<<nm;;
			}

			outputFileStream<<endl;
		} else {

			// CSV FORMATTED OUTPUT
			outputFileStream<<"time";

			for(obsIter = obsToOutput.begin(); obsIter != obsToOutput.end(); obsIter++) {
				string nm = (*obsIter)->getName();
				outputFileStream<<", "<<nm;;
			}

			if(outputGlobalFunctionValues)
				for( functionIter = globalFunctions.begin(); functionIter != globalFunctions.end(); functionIter++ )
				{
					string nm = (*functionIter)->getNiceName();
					outputFileStream<<", "<<nm;;
				}
			if(outputEventCounter) {
				string nm = "EventCount";
				outputFileStream<<", "<<nm;;
			}

			outputFileStream<<endl;
		}
	} else {
		cout<<"Warning: You cannot output observable names when outputting in Binary Mode."<<endl;
	}
}


void System::outputAllObservableCounts()
{
	outputAllObservableCounts(this->current_time,globalEventCounter);
}

void System::outputAllObservableCounts(double time)
{
	outputAllObservableCounts(time,globalEventCounter);
}



void System::outputAllObservableCounts(double cSampleTime, int eventCounter)
{
	if(!onTheFlyObservables)
	{
		for(obsIter = obsToOutput.begin(); obsIter != obsToOutput.end(); obsIter++)
		{	(*obsIter)->clear();   }

		for(molTypeIter = allMoleculeTypes.begin(); molTypeIter != allMoleculeTypes.end(); molTypeIter++ )
		{	(*molTypeIter)->addAllToObservables(); 	}

		int match = 0;

	  	// NETGEN -- this bit replaces the commented block below
	  	Complex * complex;
	  	allComplexes.resetComplexIter();
	  	while(  (complex = allComplexes.nextComplex()) )
	  	{
	  		if( complex->isAlive() && !complex->isSequestered() )
	  		{
	  			for(obsIter = speciesObservables.begin(); obsIter != speciesObservables.end(); obsIter++)
	  			{
	  				match = (*obsIter)->isObservable( complex );
	  				for (int k=0; k<match; k++) (*obsIter)->straightAdd();
	  			}
	  		}
	  	}
		/*
		for(complexIter = allComplexes.begin(); complexIter != allComplexes.end(); complexIter++) {
			if((*complexIter)->isAlive()) {
				for(obsIter = speciesObservables.begin(); obsIter != speciesObservables.end(); obsIter++) {
					match = (*obsIter)->isObservable((*complexIter));
					for(int k=0; k<match; k++) (*obsIter)->straightAdd();
				}
			}
		}
		*/
	}


	if(useBinaryOutput) {
		double count=0.0;

		outputFileStream.write((char *)&cSampleTime, sizeof(double));
		for(obsIter = obsToOutput.begin(); obsIter != obsToOutput.end(); obsIter++) {
			count=((double)(*obsIter)->getCount());
			outputFileStream.write((char *) &count, sizeof(double));
		}
		if(outputGlobalFunctionValues) {
			for( functionIter = globalFunctions.begin(); functionIter != globalFunctions.end(); functionIter++ ) {
				// AS-2021
				if ((*functionIter)->fileFunc==true) {
					if ((*functionIter)->getCtrType() == "System") {
						(*functionIter)->fileUpdate(cSampleTime);
					} else {
						(*functionIter)->fileUpdate();
					}
				}
				// AS-2021
				count=FuncFactory::Eval((*functionIter)->p);
				outputFileStream.write((char *) &count, sizeof(double));
			}
		}
		if(outputEventCounter) {
			count=eventCounter;
			outputFileStream.write((char *) &count, sizeof(double));
		}
	}
	else {
		if(!csvFormat) {
			outputFileStream<<cSampleTime;
			for(obsIter = obsToOutput.begin(); obsIter != obsToOutput.end(); obsIter++) {
				outputFileStream<<"\t"<<((double)(*obsIter)->getCount());
			}

			if(outputGlobalFunctionValues) {
				for( functionIter = globalFunctions.begin(); functionIter != globalFunctions.end(); functionIter++ ) {
					// AS-2021
					if ((*functionIter)->fileFunc==true) {
						if ((*functionIter)->getCtrType() == "System") {
							(*functionIter)->fileUpdate(cSampleTime);
						} else {
							(*functionIter)->fileUpdate();
						}
					}
					// AS-2021
					outputFileStream<<"  "<<FuncFactory::Eval((*functionIter)->p);
				}
			}
			if(outputEventCounter) {
				outputFileStream<<"\t"<<eventCounter;
			}

			outputFileStream<<endl;
		} else {
			outputFileStream<<cSampleTime;
			for(obsIter = obsToOutput.begin(); obsIter != obsToOutput.end(); obsIter++) {
				outputFileStream<<", "<<((double)(*obsIter)->getCount());
			}

			if(outputGlobalFunctionValues) {
				for( functionIter = globalFunctions.begin(); functionIter != globalFunctions.end(); functionIter++ ) {
					// AS-2021
					if ((*functionIter)->fileFunc==true) {
						if ((*functionIter)->getCtrType() == "System") {
							(*functionIter)->fileUpdate(cSampleTime);
						} else {
							(*functionIter)->fileUpdate();
						}
					}
					// AS-2021
					outputFileStream<<", "<<FuncFactory::Eval((*functionIter)->p);
				}
			}
			if(outputEventCounter) {
				outputFileStream<<", "<<eventCounter;
			}

			outputFileStream<<endl;
		}
	}



}

void System::printAllObservableCounts()
{
	printAllObservableCounts(current_time,globalEventCounter);
}

void System::printAllObservableCounts(double cSampleTime)
{
	printAllObservableCounts(cSampleTime,globalEventCounter);
}

void System::printAllObservableCounts(double cSampleTime,int eventCounter)
{	
	cout<<"Time";
	for(obsIter = obsToOutput.begin(); obsIter != obsToOutput.end(); obsIter++)
		cout<<"\t"<<(*obsIter)->getName();
	if(outputGlobalFunctionValues)
		for( functionIter = globalFunctions.begin(); functionIter != globalFunctions.end(); functionIter++ )
			cout<<"\t"<<(*functionIter)->getNiceName();
	if(outputEventCounter) {
		cout<<"\tEventCount";
	}

	cout<<endl;

  	cout<<cSampleTime;
	for(obsIter = obsToOutput.begin(); obsIter != obsToOutput.end(); obsIter++)
		cout<<"\t"<<(*obsIter)->getCount();
	if(outputGlobalFunctionValues) {
		for( functionIter = globalFunctions.begin(); functionIter != globalFunctions.end(); functionIter++ ) {
					// AS-2021
					if ((*functionIter)->fileFunc==true) {
						if ((*functionIter)->getCtrType() == "System") {
							(*functionIter)->fileUpdate(cSampleTime);
						} else {
							(*functionIter)->fileUpdate();
						}
					}
					// AS-2021
					cout<<"\t"<<FuncFactory::Eval((*functionIter)->p)<<endl;
		}
	}
	if(outputEventCounter) {
		cout<<"\t"<<eventCounter;
	}
	cout<<endl;
}


// NETGEN  moved to ComplexList
/*
void System::printAllComplexes()
{
	cout<<"All System Complexes:"<<endl;
	for(complexIter = allComplexes.begin(); complexIter != allComplexes.end(); complexIter++ )
		(*complexIter)->printDetails();
	cout<<endl;
}
*/


bool System::saveSpecies(string filename)
{
	bool debugOut = false;

	//open the output filestream
	ofstream speciesFile;
	speciesFile.open(filename.c_str());
	if(!speciesFile.is_open()) {
		cerr<<"Error in System when calling System::saveSpecies(string)!  Cannot open output stream to file "<<filename<<". "<<endl;
		cerr<<"quitting."<<endl;
		throw std::runtime_error("NFsim System error at line 2722");
	}

	cout<<"\n\nsaving list of final molecular species..."<<endl;

	// create a couple data structures to store results as we go
	list <Molecule *> molecules;
	map <int,bool> reportedMolecules;
	map <string,int> reportedSpecies;

	// loop over all the types of molecules that exist
	for(unsigned int k=0; k<allMoleculeTypes.size(); k++) {
		MoleculeType *mt = allMoleculeTypes.at(k);

		// loop over every individual molecule
		for(int j=0; j<mt->getMoleculeCount(); j++) {
			Molecule *m0 = mt->getMolecule(j);
			int uid = m0->getUniqueID();
			if(reportedMolecules.count(uid)) continue;

			molecules.clear();
			m0->traverseBondedNeighborhood(molecules, ReactionClass::NO_LIMIT);

			string speciesString;
			speciesString.reserve(128 * molecules.size());
			vector<vector<int>*> bondNumberMap;
			bool isFirst = true;

			for(Molecule *m : molecules) {
				reportedMolecules[m->getUniqueID()] = true;

				if(isFirst) {
					speciesString.append(m->getMoleculeTypeName());
					speciesString.append("(");
					isFirst = false;
				} else {
					speciesString.append(".");
					speciesString.append(m->getMoleculeTypeName());
					speciesString.append("(");
				}

				int thisID = m->getUniqueID();
				int nComp = m->getMoleculeType()->getNumOfComponents();
				for(int s=0; s<nComp; s++) {
					string compName = m->getMoleculeType()->getComponentName(s);
					if(m->getMoleculeType()->isEquivalentComponent(s)) {
						compName = m->getMoleculeType()->getEquivalenceClassComponentNameFromComponentIndex(s);
					}
					if(s==0) {
						speciesString.append(compName);
					} else {
						speciesString.append(",");
						speciesString.append(compName);
					}

					if(m->getComponentState(s) >= 0) {
						speciesString.append("~");
						speciesString.append(m->getMoleculeType()->getComponentStateName(s, m->getComponentState(s)));
					}

					if(m->isBindingSiteBonded(s)) {
						int partnerID = m->getBondedMolecule(s)->getUniqueID();
						int partnerSite = m->getBondedMoleculeBindingSiteIndex(s);
						int thisBondNumber = -1;

						int aID = thisID;
						int aSite = s;
						int bID = partnerID;
						int bSite = partnerSite;
						if(aID > bID || (aID == bID && aSite > bSite)) {
							swap(aID, bID);
							swap(aSite, bSite);
						}

						vector<int> *key = new vector<int>(4);
						(*key)[0] = aID;
						(*key)[1] = aSite;
						(*key)[2] = bID;
						(*key)[3] = bSite;

						bool foundExistingBond = false;
						for(unsigned int bnmIndex=0; bnmIndex<bondNumberMap.size(); bnmIndex++) {
							vector<int> *existing = bondNumberMap[bnmIndex];
							if((*existing)[0]==(*key)[0] && (*existing)[1]==(*key)[1] &&
							   (*existing)[2]==(*key)[2] && (*existing)[3]==(*key)[3]) {
								thisBondNumber = bnmIndex + 1;
								foundExistingBond = true;
								if(debugOut) cout<<"Found bond number: "<<thisBondNumber<<endl;
								break;
							}
						}

						if(!foundExistingBond) {
							bondNumberMap.push_back(key);
							thisBondNumber = bondNumberMap.size();
							if(debugOut) cout<<"Creating bond number: "<<thisBondNumber<<endl;
						} else {
							delete key;
						}

						speciesString.append("!");
						speciesString.append(NFutil::toString(thisBondNumber));
					}
			}

			speciesString.append(")");
			if (Compartment *comp = m->getCompartment()) {
				speciesString.append("@");
				speciesString.append(comp->getId());
			}
		}

		reportedSpecies[speciesString] += mt->getMolecule(j)->getPopulation();

		for(vector<int> *p : bondNumberMap) delete p;
		}
	}

	speciesFile<<"# nfsim generated species list for system: '"<< this->name <<"'\n";
	speciesFile<<"# warning! this feature is not yet fully tested! \n";
	for ( map<string,int>::iterator  it=reportedSpecies.begin() ; it != reportedSpecies.end(); it++ )
		speciesFile << (*it).first << "  " << (*it).second << "\n";
	speciesFile.flush();
	speciesFile.close();
	return true;
}

void System::printAllReactions()
{
	recompute_A_tot();
	cout<<"All System Reactions:"<<endl;
	for(rxnIter = allReactions.begin(); rxnIter != allReactions.end(); rxnIter++ )
	{
		(*rxnIter)->printDetails();
	}
	cout<<endl;
}


void System::printAllMoleculeTypes()
{
	cout<<"All System Molecule Types:"<<endl;
	for(molTypeIter = allMoleculeTypes.begin(); molTypeIter != allMoleculeTypes.end(); molTypeIter++ )
	{
		(*molTypeIter)->printDetails();
	}
	cout<<endl;
}

void System::outputAllMoleculeTypes() {
	for(molTypeIter = allMoleculeTypes.begin(); molTypeIter != allMoleculeTypes.end(); molTypeIter++ )
	{
		moleculeTypeFileStream <<
		(*molTypeIter)->getTypeID() << "\t" << (*molTypeIter)->getName() << endl;
	}
	moleculeTypeFileStream << this->getLastRxnTime() << "\tlast_rxn_firing_time" << endl;
	moleculeTypeFileStream << this->current_time << "\tsimulated_time" << endl;
	moleculeTypeFileStream << this->current_cpu_time << "\tcpu_time" << endl;
	moleculeTypeFileStream.close();
}

void System::outputAllRxnFiringCounts() {
	for(rxnIter = allReactions.begin(); rxnIter != allReactions.end(); rxnIter++ )
	{
		rxnListFileStream <<
		(*rxnIter)->getRxnId() << "\t" <<
			(*rxnIter)->getFireCounter() << "\t" << (*rxnIter)->getName() << endl;
	}
	rxnListFileStream.close();
}

// NETGEN  moved to ComplexList
/*
void System::outputComplexSizes(double cSampleTime)
{
	int size = 0;
	outputFileStream<<"\t"<<cSampleTime;
	for(complexIter = allComplexes.begin(); complexIter != allComplexes.end(); complexIter++ )
	{
		size = (*complexIter)->getComplexSize();
		if(size!=0) outputFileStream<<"\t"<<size;
	}
	outputFileStream<<endl;
}


double System::outputMeanCount(MoleculeType *m)
{
	int count = 0;
	int sum = 0;
	int allSum = 0;
	int allCount=0;
	int size=0;
	outputFileStream<<"\t"<<current_time;
	for(complexIter = allComplexes.begin(); complexIter != allComplexes.end(); complexIter++ )
	{
		size = (*complexIter)->getMoleculeCountOfType(m);
		if(size>=2) { count++; sum+=size;}
		if(size>=1) { allSum+=size; allCount++; }

	}
	//cout<<sum<<"/"<<count<<"   "<<allSum<<"/"<<allCount<<endl;
	if(count!=0) {
		outputFileStream<<"\t"<<((double)sum/(double)count)<<endl;
		return ((double)sum/(double)count);
	}
	else
	{
		outputFileStream<<"\t"<<0.0<<endl;
		return 0.0;
	}

	return ((double)sum/(double)count);
}


double System::calculateMeanCount(MoleculeType *m)
{
	int count = 0;
	int sum = 0;
	int allSum = 0;
	int allCount=0;
	int size=0;

	for(complexIter = allComplexes.begin(); complexIter != allComplexes.end(); complexIter++ )
	{
		size = (*complexIter)->getMoleculeCountOfType(m);
		if(size>=2) { count++; sum+=size; }
		if(size>=1) { allSum+=size; allCount++; }
	}
	return ((double)sum/(double)count);
}

void System::outputMoleculeTypeCountPerComplex(MoleculeType *m)
{
	int size = 0;
	outputFileStream<<"\t"<<current_time;
	for(complexIter = allComplexes.begin(); complexIter != allComplexes.end(); complexIter++ )
	{
		size = (*complexIter)->getMoleculeCountOfType(m);

		if(size>=1) outputFileStream<<"\t"<<size;
	}
	outputFileStream<<endl;

}
*/

void System::printIndexAndNames()
{
	cout<<"All System Molecules:"<<endl;
	int idxCounter = 0;
	for(molTypeIter = allMoleculeTypes.begin(); molTypeIter != allMoleculeTypes.end(); molTypeIter++ )
	{
		cout<<idxCounter++<<"\t"<<(*molTypeIter)->getName()<<endl;
	}
	cout<<endl<<"All System Rxns:"<<endl;
	idxCounter = 0;
	for(rxnIter = allReactions.begin(); rxnIter != allReactions.end(); rxnIter++ )
	{
		cout<<idxCounter++<<"\t"<<(*rxnIter)->getName()<<endl;
	}
	cout<<endl;
}



void System::addLocalFunction(LocalFunction *lf) {
	localFunctions.push_back(lf);
	if (lf != 0 && lf->dependsOnGlobalObservable())
		hasGlobalDependentLocalFunctions = true;
}


void System::refreshDirtyGlobalLocalFunctions() {
	if (!globalLocalFunctionsDirty) {
		// bngsim: no count a function reads changed since the last refresh,
		// so every value taken since then was taken at the counts there are.
		globalLocalFunctionEvaluatedSinceRefresh = false;
		refusePendingNegativeRateFactors();
		return;
	}
	// Clear first: evaluateOn() may update DOR propensities, which must not
	// re-enter this refresh.
	globalLocalFunctionsDirty = false;
	// bngsim: a firing takes each molecule it changes out of every observable
	// and counts it in again before it evaluates any function, so every firing
	// marks the functions stale, even where no count a function reads ends
	// where it began. Walk them only if such a count moved since the last
	// refresh, or changed after a value was taken (noteFunctionReadCountChanged).
	// Walking at every firing, a local function that read Atot = A(), a total
	// no rule changes, outside its argument took 125 s with 10000 A and B,
	// where it took 0.06 s before the refresh (ruleworld/nfsim#104).
	bool walk = globalLocalFunctionsMustWalk || !refreshCountsTaken;
	globalLocalFunctionsMustWalk = false;
	if (!refreshCountsTaken) {
		for (unsigned int i = 0; i < obsToOutput.size(); i++) {
			if (obsToOutput.at(i)->isReadByLocalFunction()) {
				refreshReadObservables.push_back(obsToOutput.at(i));
				refreshReadCounts.push_back(obsToOutput.at(i)->getCount());
			}
		}
		refreshCountsTaken = true;
	} else {
		for (unsigned int i = 0; i < refreshReadObservables.size(); i++) {
			const int c = refreshReadObservables.at(i)->getCount();
			if (c != refreshReadCounts.at(i)) {
				refreshReadCounts.at(i) = c;
				walk = true;
			}
		}
	}
	if (walk) {
		for (unsigned int i = 0; i < localFunctions.size(); i++) {
			LocalFunction *lf = localFunctions.at(i);
			if (lf != 0 && lf->dependsOnGlobalObservable())
				lf->refreshTypeIIValues();
		}
	}
	globalLocalFunctionEvaluatedSinceRefresh = false;
	refusePendingNegativeRateFactors();
}


void System::refusePendingNegativeRateFactors() {
	if (pendingNegativeRateRxns.empty()) return;
	vector <ReactionClass *> rxns;
	rxns.swap(pendingNegativeRateRxns);
	string refusal;
	for (unsigned int i = 0; i < rxns.size(); i++) {
		string why = rxns.at(i)->takePendingNegativeRateFactors();
		if (refusal.empty()) refusal = why;
	}
	if (!refusal.empty()) throw std::runtime_error(refusal);
}

void System::checkFiniteAtot() const {
	if (std::isfinite(a_tot)) return;
	for (unsigned int r = 0; r < allReactions.size(); ++r) {
		double ra = allReactions.at(r)->get_a();
		if (!std::isfinite(ra)) {
			std::ostringstream msg;
			msg << "ReactionRule " << allReactions.at(r)->getName()
			    << " has non-finite propensity (" << ra
			    << ") at time " << current_time << ".";
			throw std::runtime_error(msg.str());
		}
	}
	std::ostringstream msg;
	msg << "System has non-finite total propensity (" << a_tot
	    << ") at time " << current_time << ".";
	throw std::runtime_error(msg.str());
}


void System::evaluateAllLocalFunctions() {

	//Don't do all the work if we don't actually have to...
	if(localFunctions.size()==0) return;

	molList.clear();

	//loop through each moleculeType
	for(molTypeIter = allMoleculeTypes.begin(); molTypeIter != allMoleculeTypes.end(); molTypeIter++ ) {

		//Loop through each molecule of that type
		for(int m=0; m<(*molTypeIter)->getMoleculeCount(); m++) {
			Molecule *mol = (*molTypeIter)->getMolecule(m);

			//Only continue if we haven't yet evaluated on this complex
			if(!mol->hasEvaluatedMolecule) {

				//First, grab the molecules in the complex
				//cout<<"in evaluate all local functions"<<endl;
				mol->traverseBondedNeighborhood(molList,ReactionClass::NO_LIMIT);

				//Evaluate all local functions on this complex (#176)
				unsigned int n_lfuncs = localFunctions.size();
				for(unsigned int l=0; l<n_lfuncs; l++) {
					if (localFunctions.at(l)->getEvaluateComplexScope()) {
						// Read with species scope: one evaluation sets the value
						// on every molecule of the complex that keeps it.
						localFunctions.at(l)->evaluateOn(mol,LocalFunction::SPECIES);
					} else {
						// Read with molecule scope only: evaluate on every
						// molecule of the complex so none keep stale rates.
						for(molListIter=molList.begin(); molListIter!=molList.end(); molListIter++) {
							localFunctions.at(l)->evaluateOn(*molListIter,LocalFunction::MOLECULE);
						}
					}
				}

				//Let those molecules know they've been visited
				for(molListIter=molList.begin(); molListIter!=molList.end(); molListIter++) {
					(*molListIter)->hasEvaluatedMolecule=true;
				}

				//clear the list
				molList.clear();
			}
		}
	}

	// Now go back and clear all the molecules of thier local functions...
	for(molTypeIter = allMoleculeTypes.begin(); molTypeIter != allMoleculeTypes.end(); molTypeIter++ )
	{
		for(int m=0; m<(*molTypeIter)->getMoleculeCount(); m++)
			(*molTypeIter)->getMolecule(m)->hasEvaluatedMolecule=false;
	}


}


GlobalFunction * System::getGlobalFunctionByName(string fName) {

	//First, look for the function directly in the list of global functions
	for( GlobalFunction *gf : globalFunctions )
		if(gf->getName()==fName) {
			return gf;
		}

	//If it's not there, look up the global function reference that matches, then look up
	//the referenced function.
//	for(int i=0; i<(int)compositeFunctions.size(); i++) {
//
//	}
//
//	for( int i=0; i<(int)functionReferences.size(); i++) {
//		if(functionReferences.at(i)->name==fName) {
//			return getGlobalFunctionByName(functionReferences.at(i)->referencedFuncName);
//		}
//	}


	//cout<<"!!Warning, the system could not identify the global function: "<<fName<<".\n";
	//cout<<"The calling function might catch this, or your program might crash now."<<endl;
	return 0;
}

CompositeFunction * System::getCompositeFunctionByName(string fName)
{
	for( int i=0; i<(int)compositeFunctions.size(); i++) {
		if(compositeFunctions.at(i)->getName()==fName) {
			return compositeFunctions.at(i);
		}
	}
	//cout<<"!!Warning, the system could not identify the composite function: "<<fName<<".\n";
	//cout<<"The calling function might catch this, or your program might crash now."<<endl;
	return 0;
}

void System::finalizeCompositeFunctions()
{
	for( int i=0; i<(int)compositeFunctions.size(); i++) {
		compositeFunctions.at(i)->finalizeInitialization(this);
	}
	// bngsim: since v2.0.2 a function can call another, and every walk over
	// the calls (evaluation, the observables a rule depends on, the refresh
	// marks) recurses without a bound, so a cycle, which BioNetGen refuses
	// but a hand-written file can hold, overflowed the stack.
	vector <const CompositeFunction *> path;
	set <const CompositeFunction *> checked;
	for( int i=0; i<(int)compositeFunctions.size(); i++) {
		compositeFunctions.at(i)->refuseCallCycle(path, checked);
	}
}


LocalFunction * System::getLocalFunctionByName(string fName)
{
	for( int i=0; i<(int)localFunctions.size(); i++) {
		if(localFunctions.at(i)->getName()==fName) {
			return localFunctions.at(i);
		}
	}
	//cout<<"!!Warning, the system could not identify the local function: "<<fName<<".\n";
	//cout<<"The calling function might catch this, or your program might crash now."<<endl;
	return 0;

}


bool System::addCompositeFunction(CompositeFunction *cf) {
	this->compositeFunctions.push_back(cf);
	return true;
}




Observable * System::getObservableByName(const string& obsName)
{
	for(unsigned int i=0; i<obsToOutput.size(); i++) {
		if(obsToOutput.at(i)->getName().compare(obsName)==0) {
			return obsToOutput.at(i);
		}
	}

	cout.flush();
	cerr<<"!!Warning, the system could not identify the observable: "<<obsName<<".\n";
	cerr<<"The calling function might catch this, or your program might crash now."<<endl;
	return 0;
}



void System::addParameter(const string& name,double value) {
	this->paramMap[name]=value;
}
void System::addDerivedParameter(const string& name, ParameterExpression expr) {
	if (!expr) return;
	for (auto &entry : derivedParameters) {
		if (entry.first == name) {
			entry.second = std::move(expr);
			return;
		}
	}
	derivedParameters.emplace_back(name, std::move(expr));
}
double System::getParameter(const string& name) {
	return this->paramMap.find(name)->second;
}
double* System::getParameterPtr(const string& name) {
	map<string, double>::iterator it = this->paramMap.find(name);
	if(it == paramMap.end()) {
		cout<<"Warning! System parameter: '"<<name<<"' does not exist."<<endl;
		return NULL;
	}
	return &(it->second);
}
void System::setParameter(const string& name, double value) {
	if(paramMap.find(name)==paramMap.end()) {
		cout<<"Warning! System parameter: '"<<name<<"' does not exist and will not be updated."<<endl;
		return;
	}
	this->paramMap[name]=value;
	this->explicitlySetParameters.insert(name);
}
bool System::setCompartmentSizeParameter(const string& compartmentId, const string& parameterName) {
	Compartment *comp = getCompartment(compartmentId);
	if (comp == NULL) {
		cout << "Warning! Compartment: '" << compartmentId << "' does not exist; cannot track parameter '" << parameterName << "'." << endl;
		return false;
	}
	comp->setSizeParameterName(parameterName);
	return true;
}

bool System::setCompartmentSize(const string& compartmentId, double size) {
	Compartment *comp = getCompartment(compartmentId);
	if (comp == NULL) {
		cout << "Warning! Compartment: '" << compartmentId << "' does not exist and its size will not be updated." << endl;
		return false;
	}
	comp->setSize(size);
	return true;
}

set<string> System::functionsReachedFrom(const string& name) const {
	set<string> visited;
	vector<string> pending(1, name);
	while (!pending.empty()) {
		string current = pending.back();
		pending.pop_back();
		if (!visited.insert(current).second) continue;
		map<string, vector<string> >::const_iterator it = functionReferences.find(current);
		if (it != functionReferences.end()) {
			pending.insert(pending.end(), it->second.begin(), it->second.end());
		}
	}
	return visited;
}

void System::addTimeTable(const string& name, const vector<double>& xs, bool linear) {
	TimeTable table;
	table.xs = xs;
	table.linear = linear;
	table.read = false;
	timeTables[name] = table;
}

bool System::functionReadsTimeTable(const string& name) const {
	set<string> reached = functionsReachedFrom(name);
	for (set<string>::const_iterator it = reached.begin(); it != reached.end(); ++it) {
		if (timeTables.count(*it)) return true;
	}
	return false;
}

void System::addTimeBreakpoint(double t) {
	if (!std::isfinite(t)) return;
	timeBreakpoints.push_back(t);
	std::sort(timeBreakpoints.begin(), timeBreakpoints.end());
	timeBreakpoints.erase(
		std::unique(timeBreakpoints.begin(), timeBreakpoints.end()),
		timeBreakpoints.end());
}

void System::useTimeTablesReadBy(const string& functionName) {
	if (timeTables.empty()) return;
	set<string> reached = functionsReachedFrom(functionName);
	bool added = false;
	for (set<string>::const_iterator it = reached.begin(); it != reached.end(); ++it) {
		map<string, TimeTable>::iterator tt = timeTables.find(*it);
		if (tt == timeTables.end() || tt->second.read) continue;
		tt->second.read = true;
		added = true;
		const vector<double> &xs = tt->second.xs;
		const bool decreasing = xs.size() > 1 && xs[1] < xs[0];
		double first = std::numeric_limits<double>::infinity();
		double last = -first;
		for (size_t i = 0; i < xs.size(); i++) {
			const double x = decreasing
				? std::nextafter(xs[i], std::numeric_limits<double>::infinity()) : xs[i];
			timeBreakpoints.push_back(x);
			first = std::min(first, x);
			last = std::max(last, x);
		}
		if (tt->second.linear && first < last) linearTimeRamps.push_back(std::make_pair(first, last));
	}
	if (!added) return;
	std::sort(timeBreakpoints.begin(), timeBreakpoints.end());
	timeBreakpoints.erase(std::unique(timeBreakpoints.begin(), timeBreakpoints.end()),
		timeBreakpoints.end());
}

void System::updateCompartmentSizesFromParameters() {
	for (map<string, Compartment*>::iterator it = compartments.begin(); it != compartments.end(); ++it) {
		Compartment *comp = it->second;
		if (comp == NULL) continue;
		if (comp->hasSizeExpression()) {
			// General arithmetic volume expression: re-evaluate it against the
			// current parameter map so a change to any referenced parameter
			// refreshes the size.  A non-finite/non-positive result (e.g. an
			// unresolved name) leaves the last finite size in place.
			const double evaluated = comp->getSizeExpression()(paramMap);
			if (std::isfinite(evaluated) && evaluated > 0.0) comp->setSize(evaluated);
			continue;
		}
		const string &tracked = comp->getSizeParameterName();
		map<string, double>::iterator param = paramMap.end();
		if (!tracked.empty()) param = paramMap.find(tracked);
		if (param == paramMap.end() && paramMap.find(comp->getId()) != paramMap.end()) {
			// Fallback convention: a parameter sharing the compartment id
			// (e.g. setParameter("Vc", ...) for compartment Vc) rescales it.
			param = paramMap.find(comp->getId());
		}
		if (param != paramMap.end()) comp->setSize(param->second);
	}
}

void System::updateSystemWithNewParameters() {
	invalidatePendingEvent();

	// Recompute derived parameters (e.g. k = 2*p1) that were not explicitly
	// overridden via setParameter(), iterating until fixed point so declaration
	// order does not matter.
	for (size_t pass = 0; pass < derivedParameters.size(); ++pass) {
		bool changed = false;
		for (const auto &entry : derivedParameters) {
			if (explicitlySetParameters.count(entry.first) != 0) continue;
			const double updatedValue = entry.second(paramMap);
			if (std::isfinite(updatedValue)) {
				auto it = paramMap.find(entry.first);
				if (it == paramMap.end() || it->second != updatedValue) {
					paramMap[entry.first] = updatedValue;
					changed = true;
				}
			}
		}
		if (!changed) break;
	}

	// Refresh energy-pattern values from updated parameters before reactions rebuild rates.
	if (energyFunction != nullptr) {
		energyFunction->updateEnergiesFromSystem(this);
	}

	// Refresh expression delay slots from updated parameters before functions/reactions evaluate.
	if (hasExpressionDelays_) {
		refreshDelaySlotsAtCurrentTime();
	}

	//Update all global functions
	for(unsigned int i=0; i<this->globalFunctions.size(); i++) {
		globalFunctions.at(i)->updateParameters(this);
	}

	//Update all local functions
	for(unsigned int i=0; i<this->localFunctions.size(); i++) {
		localFunctions.at(i)->updateParameters(this);
	}

	//Update all composite functions
	for(unsigned int i=0; i<this->compositeFunctions.size(); i++) {
		compositeFunctions.at(i)->updateParameters(this);
	}

	this->evaluateAllLocalFunctions();


	//Refresh parameter-backed compartment sizes first so zero-order
	// volume factors below observe the new volumes (ruleworld/nfsim#105).
	this->updateCompartmentSizesFromParameters();

	//Refresh zero-order synthesis volume factors from current sizes.
	for(unsigned int r=0; r<allReactions.size(); r++) {
		allReactions.at(r)->refreshZeroOrderVolumeFactor();
		allReactions.at(r)->refreshReactantVolumeFactor();
	}

	//Update all reactions
	for(unsigned int r=0; r<allReactions.size(); r++) {
		allReactions.at(r)->markGlobalObservableDirty();
		allReactions.at(r)->resetBaseRateFromSystemParamter();
		// Functional (observable-dependent) zero-order reactions carry no
		// baseRateParameterName, so resetBaseRateFromSystemParamter() is a
		// no-op for them; still refresh the rescaled propensity.
		if (allReactions.at(r)->usesZeroOrderVolumeScaling()) {
			allReactions.at(r)->update_a();
		}
	}


	//Update Atot (the total propensity of the system)
	this->recompute_A_tot();
	// The counts are settled, so a parameter that makes a local function's rate
	// negative is refused here, at the write that made it.
	this->refusePendingNegativeRateFactors();

}
void System::printAllParameters() {
	if(paramMap.size()==0) cout<<"no system parameters to print."<<endl;
	else cout<<"List of all system parameters:"<<endl;
	map<string,double>::iterator iter;
	for( iter = paramMap.begin(); iter != paramMap.end(); iter++ ) {
		cout << "\t" << iter->first << " = " << iter->second << endl;
	}
}

void System::printAllFunctions() {
	cout<<"System Global Functions: "<<endl;
	for(unsigned int i=0; i<this->globalFunctions.size(); i++) {
		globalFunctions.at(i)->printDetails(this);
	}

	cout<<"\nSystem Composite Functions: "<<endl;
	for(unsigned int i=0; i<this->compositeFunctions.size(); i++) {
		compositeFunctions.at(i)->printDetails(this);
	}

	cout<<"\nSystem Local Functions: "<<endl;
	for(unsigned int i=0; i<this->localFunctions.size(); i++) {
		localFunctions.at(i)->printDetails(this);
	}
}

void System::outputAllPropensities(double time, int rxnFired)
{
	if(!propensityDumpStream.is_open()) {

		validateOutputName(this->name);
		string filename = this->name+"_propensity.txt";
		propensityDumpStream.open(filename.c_str());


		if(!outputFileStream.is_open()) {
				cerr<<"Error in System!  cannot open output stream to file "<<filename<<". "<<endl;
				cerr<<"quitting."<<endl;
				throw std::runtime_error("NFsim System error at line 3385");
		}

		propensityDumpStream<<"time rxn";
		for(unsigned int r=0; r<allReactions.size(); r++) {
			propensityDumpStream<<" ";
			propensityDumpStream<<allReactions[r]->getName();
			for(int rl=0; rl<allReactions[r]->getNumOfReactants(); rl++) {
				propensityDumpStream<<" rL"<<NFutil::toString(rl);
			}
		}
		propensityDumpStream<<endl;
	}

	propensityDumpStream<<time<<" "<<allReactions.at(rxnFired)->getName();
	for(unsigned int r=0; r<allReactions.size(); r++) {
		propensityDumpStream<<" ";
			propensityDumpStream<<allReactions[r]->get_a();
			for(int rl=0; rl<allReactions[r]->getNumOfReactants(); rl++) {
				propensityDumpStream<<" "<<NFutil::toString((int)allReactions[r]->getReactantCount(rl));
		}
	}
	propensityDumpStream<<endl;


}

NFstream& System::getConnectedRxnFileStream()
{
    return connectedRxnFileStream;
}

NFstream& System::getConnectedRxnListFileStream()
{
    return connectedRxnListFileStream;
}
NFstream& System::getReactionFileStream()
{
    return reactionOutputFileStream;
}

NFstream& System::getOutputFileStream()
{
    return outputFileStream;
}

std::size_t System::trackObservableForDelay(const std::string& obsName)
{
    auto it = trackedDelayObsByName_.find(obsName);
    if (it != trackedDelayObsByName_.end()) {
        return it->second;
    }
    Observable* obs = getObservableByName(obsName);
    if (obs == nullptr) {
        throw std::runtime_error("delay() references unknown observable '" + obsName + "'");
    }
    const std::size_t idx = trackedDelayObservables_.size();
    trackedDelayObservables_.push_back(obs);
    trackedDelayObsByName_.emplace(obsName, idx);
    return idx;
}

std::string System::registerDelaySlot(
    double lag,
    bng::compile::ResolvedExpression expr,
    std::unordered_map<std::size_t, std::size_t> obsIndexToTracked,
    std::unordered_map<std::string, bng::compile::ResolvedExpression> helperFunctions,
    bng::compile::ResolvedExpression lagExpr)
{
    const std::size_t slotIdx = delaySlots_.size();
    std::string slotName = "__DELAY_SLOT_" + std::to_string(slotIdx) + "__";
    DelaySlot slot;
    slot.name = slotName;
    slot.lag = lag;
    slot.expr = std::move(expr);
    slot.lagExpr = std::move(lagExpr);
    slot.obsIndexToTracked = std::move(obsIndexToTracked);
    slot.helperFunctions = std::move(helperFunctions);
    delaySlots_.push_back(std::move(slot));
    delaySlotValues_.push_back(0.0);
    hasExpressionDelays_ = true;
    return slotName;
}

double System::evaluateDelaySlotWithValues(
    const DelaySlot& slot,
    double evalTime,
    const std::vector<double>& obsValues) const
{
    bng::compile::RateEvaluationContext ctx;
    ctx.time = std::max(delayInitialTime_, evalTime - slot.lag);
    ctx.resolveParameter = [this](std::size_t, const std::string& pName) -> double {
        return const_cast<System*>(this)->getParameter(pName);
    };
    ctx.resolveObservable = [&slot, &obsValues](std::size_t obsIdx, const std::string&) -> double {
        auto it = slot.obsIndexToTracked.find(obsIdx);
        if (it == slot.obsIndexToTracked.end() || it->second >= obsValues.size()) {
            throw std::runtime_error("Unresolved observable index in NFsim delay() slot");
        }
        return obsValues[it->second];
    };
    ctx.resolveFunction = [&slot, &ctx](const std::string& fnName, const std::vector<double>& args) -> double {
        if (!args.empty()) {
            throw std::runtime_error("Parameterized function inside NFsim delay() is not supported");
        }
        auto it = slot.helperFunctions.find(fnName);
        if (it == slot.helperFunctions.end()) {
            throw std::runtime_error("Unresolved function '" + fnName + "' in NFsim delay() slot");
        }
        return it->second.evaluate(ctx);
    };
    ctx.resolveIdentifier = [this](const std::string& id) -> double {
        return const_cast<System*>(this)->getParameter(id);
    };
    return slot.expr.evaluate(ctx);
}

void System::initDelayHistory()
{
    if (!hasExpressionDelays_) return;
    delayInitialTime_ = current_time;
    std::vector<double> lags;
    lags.reserve(delaySlots_.size());
    for (const auto& slot : delaySlots_) {
        if (slot.lag > 0.0) {
            lags.push_back(slot.lag);
        }
    }
    delayHistory_.configure(trackedDelayObservables_.size(), lags);
    for (auto& slot : delaySlots_) {
        slot.lagIndex = delayHistory_.findLagIndex(slot.lag);
    }
    delaySnapshotScratch_.resize(trackedDelayObservables_.size());
    for (std::size_t i = 0; i < trackedDelayObservables_.size(); ++i) {
        delaySnapshotScratch_[i] = static_cast<double>(trackedDelayObservables_[i]->getCount());
    }
    delayHistory_.recordInitial(current_time, delaySnapshotScratch_);
    refreshDelaySlotsAtCurrentTime();
}

void System::recordDelayHistoryIfChanged(double t)
{
    if (!hasExpressionDelays_) return;
    for (std::size_t i = 0; i < trackedDelayObservables_.size(); ++i) {
        delaySnapshotScratch_[i] = static_cast<double>(trackedDelayObservables_[i]->getCount());
    }
    delayHistory_.recordIfChanged(t, delaySnapshotScratch_);
}

double System::nextDelayKnotTime(double t) const noexcept
{
    if (!hasExpressionDelays_) return std::numeric_limits<double>::infinity();
    return delayHistory_.nextKnotTime(t);
}

bool System::advanceDelayHistoryTo(double t)
{
    if (!hasExpressionDelays_) return false;
    const bool moved = delayHistory_.advanceTo(t);
    if (moved) {
        refreshDelaySlotsAtCurrentTime();
    }
    return moved;
}

void System::refreshDelaySlotsAtCurrentTime()
{
    if (!hasExpressionDelays_) return;
    for (std::size_t i = 0; i < delaySlots_.size(); ++i) {
        const auto& slot = delaySlots_[i];
        const auto& vals = delayHistory_.valuesAtLagIndex(slot.lagIndex);
        delaySlotValues_[i] = evaluateDelaySlotWithValues(slot, current_time, vals);
    }
}

void System::refreshDelayDependentPropensities()
{
    if (!hasExpressionDelays_) return;
    recompute_A_tot();
}

void System::validateConstantDelaysOnContinuation(const std::map<std::string, double>& newParams) const
{
    auto evalWithParams = [&newParams](
        const bng::compile::ResolvedExpression& expr,
        const std::unordered_map<std::string, bng::compile::ResolvedExpression>& helperFuncs) -> double {
        bng::compile::RateEvaluationContext ctx;
        ctx.resolveParameter = [&newParams](std::size_t, const std::string& pName) -> double {
            auto it = newParams.find(pName);
            if (it == newParams.end()) {
                throw std::runtime_error("Missing parameter '" + pName + "' during delay validation");
            }
            return it->second;
        };
        ctx.resolveFunction = [&helperFuncs, &ctx](const std::string& fnName, const std::vector<double>&) -> double {
            auto it = helperFuncs.find(fnName);
            if (it == helperFuncs.end()) {
                throw std::runtime_error("Missing helper function '" + fnName + "' during delay validation");
            }
            return it->second.evaluate(ctx);
        };
        ctx.resolveIdentifier = [&newParams](const std::string& pName) -> double {
            auto it = newParams.find(pName);
            if (it == newParams.end()) {
                throw std::runtime_error("Missing parameter '" + pName + "' during delay validation");
            }
            return it->second;
        };
        return expr.evaluate(ctx);
    };
    if (hasExpressionDelays_) {
        for (const auto& slot : delaySlots_) {
            if (slot.lagExpr.kind == bng::compile::ResolvedExpressionKind::Unresolved) continue;
            const double newLag = evalWithParams(slot.lagExpr, slot.helperFunctions);
            if (!std::isfinite(newLag) ||
                std::abs(newLag - slot.lag) > 1e-12 * std::max(1.0, std::abs(slot.lag))) {
                throw std::runtime_error(
                    "Continuation requires delays to remain constant across legs");
            }
        }
    }
    if (hasDelayedRules_) {
        for (const ReactionClass* rxn : allReactions) {
            if (rxn == nullptr || !rxn->hasDelay()) continue;
            const auto& expr = rxn->getDelayExpr();
            if (expr.kind == bng::compile::ResolvedExpressionKind::Unresolved) continue;
            const double newDelay = evalWithParams(expr, rxn->getDelayHelperFunctions());
            const double oldDelay = rxn->getDelayDuration();
            if (!std::isfinite(newDelay) ||
                std::abs(newDelay - oldDelay) > 1e-12 * std::max(1.0, std::abs(oldDelay))) {
                throw std::runtime_error(
                    "Continuation requires delays to remain constant across legs");
            }
        }
    }
}

void System::scheduleDelayedReaction(double completionTime, PendingDelayedReaction entry)
{
    pendingCompletions_.push(completionTime, std::move(entry));
}

double System::nextPendingCompletionTime() const noexcept
{
    if (!hasDelayedRules_) return std::numeric_limits<double>::infinity();
    return pendingCompletions_.nextTime();
}

bool System::processPendingCompletionsAt(double t)
{
    if (!hasDelayedRules_ || pendingCompletions_.empty()) return false;
    bool applied = false;
    const double tol = 1e-15 * std::max(1.0, std::abs(t));
    while (!pendingCompletions_.empty() && pendingCompletions_.nextTime() <= t + tol) {
        auto item = pendingCompletions_.pop();
        if (item.payload.reaction != nullptr) {
            item.payload.reaction->completeDelayed(item.payload);
            applied = true;
        }
    }
    return applied;
}

void System::clearPendingCompletions()
{
    while (!pendingCompletions_.empty()) {
        auto item = pendingCompletions_.pop();
        for (MappingSet* ms : item.payload.clonedMappingSets) {
            delete ms;
        }
    }
}

// // friend functions
// template<class T>
// NFstream& operator<<(NFstream& nfstream, const T& value)
// {
//     if (nfstream.useFile_)
// 	nfstream.file_ << value;
//     else
// 	nfstream.str_ << value;

//     return nfstream;
// }
