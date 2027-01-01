/*
 * logClassSelector.cpp
 *
 *  Created on: Jul 23, 2009
 *      Author: msneddon
 */



#include <cmath>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include "reactionSelector.hh"

using namespace std;
using namespace NFcore;




LogClassSelector::LogClassSelector(vector <ReactionClass *> &rxns, System *sys) :
	ReactionSelector(sys)
{
	//First, make sure the Rxn IDs match the index, so we don't get confused later
	for(unsigned int r=0; r<rxns.size(); r++) {
		rxns.at(r)->update_a();
		if((int)r!=rxns.at(r)->getRxnId()) {
			cerr<<"Internal Error in LogClassSelector: RxnIDs do not match position in vector."<<endl;
			cerr<<"For now, just turn off the LogClassSelector."<<endl;
			throw std::runtime_error("NFsim runtime error in NFcore/reactionSelector/logClassSelector.cpp:28");
		}
	}

	// Cover the full IEEE-754 double exponent range [-1074, +1023] plus a
	// dedicated inactive bucket at -minClassLimit (-1075) for zero propensities.
	maxClassLimit = 1024;
	minClassLimit = 1075;
	Atot = 0;
	n_reactions = static_cast<int>(rxns.size());
	reactionClassList = nullptr;

	n_activeLogClasses = 0;


	//Create the log class data structures
	if(maxClassLimit>minClassLimit) totalLogClassCount=maxClassLimit*2+1;
	else totalLogClassCount=minClassLimit*2+1;

	this->logClassList = new ReactionClass **[totalLogClassCount];
	this->logClassList = &logClassList[(totalLogClassCount-1)/2];

	this->logClassSize = new int [totalLogClassCount];
	this->logClassSize = &logClassSize[(totalLogClassCount-1)/2];
	this->logClassCapacity = new int [totalLogClassCount];
	this->logClassCapacity = &logClassCapacity[(totalLogClassCount-1)/2];
	this->logClassPropensity = new double [totalLogClassCount];
	this->logClassPropensity = &logClassPropensity[(totalLogClassCount-1)/2];

	this->isLogClassActive = new bool [totalLogClassCount];
	this->isLogClassActive = &isLogClassActive[(totalLogClassCount-1)/2];


	this->mapRxnIdToLogClass = new int [n_reactions];
	this->mapRxnIdToLogClassPosition = new int [n_reactions];


	activeLogClasses = new int [totalLogClassCount];
	for(int i=0; i<totalLogClassCount; i++) {
		activeLogClasses[i]=0;
	}



	const int halfSpan = (totalLogClassCount - 1) / 2;
	for(int i=-halfSpan; i<=halfSpan; i++) {
		logClassSize[i]=0;
		logClassCapacity[i]=0;
		logClassPropensity[i]=0;
		isLogClassActive[i]=false;
		logClassList[i] = nullptr;
	}


	//Put the reactions in their starting classes
	int currentClass = 0; double current_a=0;
	for(int r=0; r<n_reactions; r++)
	{
		mapRxnIdToLogClass[r]=0;
		mapRxnIdToLogClassPosition[r]=-1;

		current_a = rxns.at(r)->get_a();
		currentClass=calculateClass(current_a);
		place(rxns.at(r),currentClass,current_a);
	}

	refactorPropensities();

	if (getenv("NFSIM_LOGSEL_STATS") != nullptr) {
		for(int i=-halfSpan; i<=halfSpan; i++) {
			if (logClassSize[i] == 0) continue;
			cout<<"logClassList["<<i<<"], size= "<<logClassSize[i];
			cout<<" / "<<logClassCapacity[i]<<"  atot= "<<logClassPropensity[i];
			cout<<" is active: "<<isLogClassActive[i]<<endl;
		}
	}

}


void LogClassSelector::setLogClassToActive(int logClass)
{
	if (isLogClassActive[logClass]) return;
	isLogClassActive[logClass] = true;
	int pos = n_activeLogClasses;
	while (pos > 0 && activeLogClasses[pos - 1] < logClass) {
		activeLogClasses[pos] = activeLogClasses[pos - 1];
		--pos;
	}
	activeLogClasses[pos] = logClass;
	this->n_activeLogClasses++;
}


void LogClassSelector::setLogClassToInactive(int logClass)
{
	if (!isLogClassActive[logClass]) return;
	isLogClassActive[logClass] = false;
	for (int pos = 0; pos < n_activeLogClasses; ++pos) {
		if (activeLogClasses[pos] == logClass) {
			for (int k = pos; k + 1 < n_activeLogClasses; ++k) {
				activeLogClasses[k] = activeLogClasses[k + 1];
			}
			this->n_activeLogClasses--;
			break;
		}
	}
}


void LogClassSelector::place(ReactionClass *r,int logClass,double a)
{
	//If capacity is exceeded, then we have to allocate more space
	if(this->logClassSize[logClass]>=this->logClassCapacity[logClass]) {
		//Determine the new capacity for the log class
		int oldCap = logClassCapacity[logClass];
		int newCap = oldCap == 0 ? 4 : oldCap+oldCap/2;
		if(newCap <= oldCap) newCap = oldCap + 4;

		//create the new log class and copy over the new data
		ReactionClass ** singleLogClass = new ReactionClass *[newCap];
		for(int k=0; k<oldCap; k++)
			singleLogClass[k]=logClassList[logClass][k];
		for(int k=oldCap; k<newCap; k++)
			singleLogClass[k]=nullptr;

		//delete the old data
		delete [] logClassList[logClass];

		//copy over the new array
		logClassList[logClass] = singleLogClass;
		logClassCapacity[logClass] = newCap;
	}

	//Put the new data in the correct log class, and remember where we
	//put this reaction in the logClass list
	logClassList[logClass][logClassSize[logClass]] = r;
	mapRxnIdToLogClass[r->getRxnId()]=logClass;
	mapRxnIdToLogClassPosition[r->getRxnId()]=logClassSize[logClass];

	//update the size and propensities (keep dedicated zero bucket inactive)
	logClassSize[logClass]++;
	if (logClass > -minClassLimit) {
		if(!isLogClassActive[logClass]) setLogClassToActive(logClass);
		logClassPropensity[logClass]+=a;
	}
}



LogClassSelector::~LogClassSelector()
{
	const int halfSpan = (totalLogClassCount - 1) / 2;
	/* The class histogram is useful when tuning but must not be printed on
	 * every run; it corrupted stdout for any caller parsing simulator output. */
	if (getenv("NFSIM_LOGSEL_STATS") != nullptr) {
		for(int i=-halfSpan; i<=halfSpan; i++) {
			if (logClassSize[i] == 0) continue;
			cout<<"logClassList["<<i<<"], size= "<<logClassSize[i];
			cout<<" / "<<logClassCapacity[i]<<"  atot= "<<logClassPropensity[i];
			cout<<" is active: "<<isLogClassActive[i]<<endl;
		}
	}

	for (int i = -halfSpan; i <= halfSpan; ++i) {
		delete [] logClassList[i];
	}
	delete [] (logClassList - halfSpan);
	delete [] (logClassSize - halfSpan);
	delete [] (logClassCapacity - halfSpan);
	delete [] (logClassPropensity - halfSpan);
	delete [] (isLogClassActive - halfSpan);
	delete [] activeLogClasses;
	delete [] mapRxnIdToLogClass;
	delete [] mapRxnIdToLogClassPosition;
}

double LogClassSelector::refactorPropensities()
{
	//First, we have to clear all
	Atot = 0;
	n_activeLogClasses = 0;
	int trla_index=0;
	ReactionClass **tempRxnListArray = new ReactionClass *[n_reactions];
	const int halfSpan = (totalLogClassCount - 1) / 2;

	for(int i=-halfSpan; i<=halfSpan; i++) {
		for(int k=0; k<logClassSize[i]; k++) {
			tempRxnListArray[trla_index] = logClassList[i][k];
			logClassList[i][k] = nullptr;
			tempRxnListArray[trla_index]->update_a();
			trla_index++;
		}
		logClassSize[i]=0;
		logClassPropensity[i]=0;
		isLogClassActive[i]=false;
	}


	//Then we can reinsert the reactions into their classes
	int currentClass = 0; double current_a=0;
	for(int r=0; r<n_reactions; r++)
	{
		current_a = tempRxnListArray[r]->get_a();
		if (!std::isfinite(current_a)) {
			delete [] tempRxnListArray;
			throw std::runtime_error("NFsim LogClassSelector encountered non-finite reaction propensity");
		}
		currentClass=calculateClass(current_a);
		if (currentClass > -minClassLimit && current_a > 0.0) Atot += current_a;
		place(tempRxnListArray[r],currentClass,current_a);
	}

	delete [] tempRxnListArray;
	return Atot;
}


double LogClassSelector::update(ReactionClass *r,double oldA, double newA)
{
	if (!std::isfinite(newA)) {
		throw std::runtime_error("NFsim LogClassSelector encountered non-finite reaction propensity");
	}
	int oldClass = mapRxnIdToLogClass[r->getRxnId()];
	int newClass = calculateClass(newA);
	const double clampedOld = (oldClass > -minClassLimit && std::isfinite(oldA) && oldA > 0.0) ? oldA : 0.0;
	const double clampedNew = (newClass > -minClassLimit && newA > 0.0) ? newA : 0.0;

	//If the class doesn't change, just update the propensities
	if(oldClass==newClass) {
		if (newClass > -minClassLimit) {
			logClassPropensity[newClass]-=clampedOld;
			logClassPropensity[newClass]+=clampedNew;
			if (logClassPropensity[newClass] < 0.0) logClassPropensity[newClass] = 0.0;
		}
	}

	//If the class does change, we need to move the reaction
	else {

		//First remove from the original log class, by swapping in the
		//rule in the last position, if there was one.  Otherwise, we just
		//remove it.
		int oldPos = mapRxnIdToLogClassPosition[r->getRxnId()];
		if(oldPos==(logClassSize[oldClass]-1)){
			//at the last pos already, so special handling is required
			logClassList[oldClass][logClassSize[oldClass]-1] = nullptr;
			logClassSize[oldClass]--;

		} else {
			logClassList[oldClass][oldPos] = logClassList[oldClass][logClassSize[oldClass]-1];
			logClassList[oldClass][logClassSize[oldClass]-1] = nullptr;
			mapRxnIdToLogClassPosition[logClassList[oldClass][oldPos]->getRxnId()]=oldPos;
			logClassSize[oldClass]--;
		}
		if(logClassSize[oldClass]==0) {
			logClassPropensity[oldClass] = 0;
			if (isLogClassActive[oldClass]) setLogClassToInactive(oldClass);
		}
		else if (oldClass > -minClassLimit) {
			logClassPropensity[oldClass]-=clampedOld;
			if (logClassPropensity[oldClass] < 0.0) logClassPropensity[oldClass] = 0.0;
		}


		//And put the rxn into the new class
		this->place(r,newClass,newA);
	}


	Atot-=clampedOld;
	Atot+=clampedNew;
	if (Atot < 0.0) Atot = 0.0;
	return Atot;
}



double LogClassSelector::getNextReactionClass(ReactionClass *&rc)
{
	rc = nullptr;
	if (!std::isfinite(Atot)) {
		throw std::runtime_error("NFsim LogClassSelector encountered non-finite total propensity");
	}
	if (!(Atot > 0.0) || n_activeLogClasses <= 0) {
		return -1.0;
	}

	//Generate the random number based on the total propensity
	double randNum = sys_->getRNG().random(Atot);

	//First, we select the next class to fire based on the propensities
	double a_sum=0; int selectedClass=0; int c=0;
	bool foundClass = false;
	int lastNonEmptyClass = 0;
	double lastNonEmptyAsum = 0.0;

	for(int actIndex=0; actIndex<n_activeLogClasses; actIndex++)
	{
		c=activeLogClasses[actIndex];
		if (logClassSize[c] <= 0 || logClassPropensity[c] <= 0.0) continue;
		a_sum += logClassPropensity[c];
		lastNonEmptyClass = c;
		lastNonEmptyAsum = a_sum;
		if(randNum <= a_sum)
		{
			selectedClass = c;
			foundClass = true;
			break;
		}
	}
	if (!foundClass) {
		if (lastNonEmptyAsum <= 0.0) return -1.0;
		selectedClass = lastNonEmptyClass;
		a_sum = lastNonEmptyAsum;
	}

	// Rejection method using exact binary-exponent upper bound:
	// every rule in class k satisfies 2^k <= a < 2^(k+1), so acceptance
	// probability is in [0.5, 1.0) across the full IEEE-754 double range.
	const double upperBound = (selectedClass >= 1023)
		? std::numeric_limits<double>::max()
		: std::ldexp(1.0, selectedClass + 1);

	int randRule = 0;
	double randRule_A = 0.0;
	double weight = 0.0;
	bool accepted = false;
	for (int attempt = 0; attempt < 1024; ++attempt) {
		randRule = sys_->getRNG().random_int(0, logClassSize[selectedClass]);
		randRule_A = logClassList[selectedClass][randRule]->get_a();
		weight = upperBound * sys_->getRNG().random(1);
		if (weight <= randRule_A && randRule_A > 0.0) {
			accepted = true;
			break;
		}
	}
	if (!accepted) {
		double classSum = 0.0;
		for (int i = 0; i < logClassSize[selectedClass]; ++i) {
			const double ai = logClassList[selectedClass][i]->get_a();
			if (ai > 0.0) classSum += ai;
		}
		if (classSum <= 0.0) return -1.0;
		double target = sys_->getRNG().random(classSum);
		double acc = 0.0;
		randRule = logClassSize[selectedClass] - 1;
		for (int i = 0; i < logClassSize[selectedClass]; ++i) {
			const double ai = logClassList[selectedClass][i]->get_a();
			if (ai > 0.0) {
				acc += ai;
				if (target <= acc) {
					randRule = i;
					break;
				}
			}
		}
	}

	//we have our rule
	rc=logClassList[selectedClass][randRule];

	// Return the residual within the selected log-class interval (analogous to DirectSelector)
	// so callers can use the returned value in the same way.
	double last_a_sum = a_sum - logClassPropensity[selectedClass];
	double residual = randNum - last_a_sum;
	if (residual < 0.0) residual = 0.0;
	return residual;







	//WARNING - DO NOT USE THE DEFAULT C++ RANDOM NUMBER GENERATOR FOR THIS STEP
	// - IT INTRODUCES SMALL NUMERICAL ERRORS CAUSING THE ORDER OF RXNS TO
	//   AFFECT SIMULATION RESULTS
//	for(int c=0; r<n_reactions; r++) {
//		a_sum += reactionClassList[r]->get_a();
//		if(randNum <= a_sum)
//		{
//			rc = reactionClassList[r];
//			return (randNum-last_a_sum);
//		}
//		last_a_sum = a_sum;
//	}
//
//	cerr<<"Error in Direct Reaction Selector: randNum exceeds a_sum!!!"<<endl;
//	cerr<<"randNum: "<<randNum<<"  a_sum: "<< a_sum<<" running a_tot:"<<Atot<<endl;
//	return -1;
}


double LogClassSelector::getAtot()
{
	return Atot;
}



int LogClassSelector::calculateClass(double a) {
	if (!(a > 0.0) || !std::isfinite(a)) {
		return -minClassLimit;
	}
	int exp = 0;
	std::frexp(a, &exp);
	int logClass = exp - 1;
	if (logClass > maxClassLimit) logClass = maxClassLimit;
	else if (logClass < -minClassLimit + 1) logClass = -minClassLimit + 1;
	return logClass;


	//       double totalPropensity = sv->getTotalPropensity();
	//       int lclass = 0;
	//       if (totalPropensity == 0) {
	//               lclass = numeric_limits<int>::min();
	//       } else if (totalPropensity > 1) {
	//               int e = (int)totalPropensity;
	//               while (e>1) {
	//                       e = e >> 1;
	//                       i+=1;
	//               }
	//               lclass = i;
	//       } else if (totalPropensity < 1) {
	//               double d = totalPropensity;
	//               while (d < 1) {
	//                       d *= 2;
	//                       i-= 1;
	//               }
	//               lclass = i;
	//       } else if (totalPropensity == 1)
	//               lclass = 0;
	//
	//       return lclass;

}






//
//void System::singleSpatialStep() {
//       double v = 0;
//       double weight = 0;
//       int chosen_class;
//       int chosen;
//       int size;
//       map<int, double>::iterator iter, end;
//       // this is the new simulation step
//       current_time -= (1./a_tot)*(1.-NR::ran2(idum));
//
//       cerr << "here 0: " << a_tot << endl;
//
//       // choose a logarithmic class
//       v = a_tot*NR::ran2(idum);
//       for (iter = lweimap.begin(); iter != lweimap.end(); iter++)
//               cerr << iter->first << " " << iter->second << endl;
//       iter = lweimap.begin();
//       weight = iter->second;
//       while (weight <= v) {
//               iter++;
//               weight += iter->second;
////              if (iter == lweimap.end()) {
//       //              cerr << "fuck something is wrong" << endl;
//       //              for (iter = lweimap.begin(); iter != lweimap.end(); iter++)
//                               //cerr << iter->first << " " << iter->second << endl;
//       //              exit(1);
//               //}
//
//       }
//       chosen_class = iter->first;
//       // choose a subvolume
//       cerr << "here1 chose class " << iter->first <<  endl;
//       size = numberOfSubvolumesInLClass[chosen_class];
//       cerr << "here2 " << size << endl;
//       Subvolume *sv;
//       do {
//               chosen = (int)(size*NR::ran2(idum));
//               sv = lsubmap[chosen_class][chosen];
//               weight = pow(2,chosen_class+1)*NR::ran2(idum);
//       } while (sv->getTotalPropensity() < weight);
//
//       cerr << "here3 chose " << sv->getIndex() << endl;
//
//       // remember the propensity of the chosen subvolume
//       double oldProp = sv->getTotalPropensity();
//
//       // vector for passing to pickReaction to obtain relevant information
//       // vec[0] tells me how many compartments are affected by firing a reaction
//       // vec[1] returns the index of the first affected subvolume
//       // vec[2] returns the index of the second affected subvolume
//       // vec[3] returns the propensity of the second affected subvolume before the
//reaction fired
//       vector<double> vec(4);
//       sv->pickReaction(vec);
//       cerr << "hier4" << endl;
//       // update the membership of the subvolume(s) in the logarithmic classes
//       updateSubvolume(sv, chosen_class, oldProp);
//       // was the reaction a diffusion reaction ?
//       if (vec[0] == 2) {
////              cerr << "updating second" << endl;
//               updateSubvolume((*subvolumes)[vec[2]], subvolumesLClasses[vec[2]], vec[3]);
//       } else if (vec[0] != 1 || vec[0] != 2) {
//               cerr << "something went seriously wrong in the singleSpatialStep of the
//logarithmic classes algorithm ... leaving ... "
//                        << endl;
//               exit(1);
//       }
//}
//
//void System::updateSubvolume(Subvolume *sv, int oldClass, double oldProp) {
//       cerr << "in updateSubvolume old " << oldClass <<  " " << oldProp;
//       // calculate new logarithmic class
//
//       sv->updatePropensities();
//       int newClass = calcLClass(sv);
//       cerr << " new class and prop: " <<  newClass << " " << sv->getTotalPropensity()
//<< " " << sv->getIndex() << endl;
//
//       // change propensities in logarithmic class
//       // note that the total propensity of the system is updated by
//updateRxnMembership of the molecule class
//       // as well as removeFromSubvolume if the molecule class. hence we do not need
//to do that here
//       lweimap[oldClass] -= oldProp;
//       lweimap[newClass] += sv->getTotalPropensity();
//
//       // only do something if subvolume is in a new subvolume
//       if (newClass != oldClass) {
//               // get the number of elements that can be stored in the old lclass
//               int oldMax = lsubmap[oldClass].size();
//               // get the number of element currently stored in the old lclass
//               int oldEnd = numberOfSubvolumesInLClass[oldClass];
//               // remember position of subvolume in vector ...
//               int oldPos = subvolumesLClassesPositions[sv->getIndex()];
//
//               // get the number of elements that can be stored in the new lclass
//               int newMax = lsubmap[newClass].size();
//               // get the number of elements currently stored in the new lclass
//               int newEnd = numberOfSubvolumesInLClass[newClass];
//
//               // change logarithmic class of this subvolume in subvolumesLClasses vector
//               subvolumesLClasses[sv->getIndex()] = newClass;
//
//               // remove subvolume from current class
//               if (oldPos == oldEnd-1)
//                       numberOfSubvolumesInLClass[oldClass] -= 1;
//               else {
//                       // index of subvolume that has to be moved to the now vacant position
//                       int movedSubvolumeIndex = lsubmap[oldClass].at(oldEnd-1)->getIndex();
//                       lsubmap[oldClass].at(oldPos) = (*subvolumes)[movedSubvolumeIndex];
//                       subvolumesLClassesPositions[movedSubvolumeIndex] = oldPos;
//                       numberOfSubvolumesInLClass[oldClass] -= 1;
//               }
//
//               // insert subvolume into new class
//               if (newEnd == newMax)
//                       lsubmap[newClass].push_back(sv);
//               else
//                       lsubmap[newClass].at(newEnd) = sv;
//               subvolumesLClassesPositions[sv->getIndex()] = newEnd;
//               numberOfSubvolumesInLClass[newClass]+=1;
//       }
//       lweimap[numeric_limits<int>::min()] = 0;
//}
//
//void System::prepareForLogarithmicClasses() {
//       // initialise the logarithmic classes of the system
//       int lclass = 0;
//       for (svit = subvolumes->begin(); svit != subvolumes->end(); ++svit) {
//               lclass = calcLClass(*svit);
//               lsubmap[lclass].push_back(*svit);
//               lweimap[lclass] += (*svit)->getTotalPropensity();
//               subvolumesLClasses.push_back(lclass);
//               subvolumesLClassesPositions.push_back(numberOfSubvolumesInLClass[lclass]++);
//       }
//       // calculate the total propensity
//       a_tot = 0;
//       map<int, double>::iterator mit;
//       for (mit = lweimap.begin(); mit != lweimap.end(); ++mit) {
//               a_tot += mit->second;
//       }
////      cerr << "a tot" << a_tot << endl;
//       lweimap[numeric_limits<int>::min()] = 0;
//}
//
//// sollte das hier nicht ins system ... ein subvolumen sollte nicht wissen zur
//welchen logarithmischen klasse es gehoert.
//// in der ueberarbeitung musst du den scheiss hier rausschmeissen.
//int System::calcLClass(Subvolume *sv) {
//       int i=0;
//       double totalPropensity = sv->getTotalPropensity();
//       int lclass = 0;
//       if (totalPropensity == 0) {
//               lclass = numeric_limits<int>::min();
//       } else if (totalPropensity > 1) {
//               int e = (int)totalPropensity;
//               while (e>1) {
//                       e = e >> 1;
//                       i+=1;
//               }
//               lclass = i;
//       } else if (totalPropensity < 1) {
//               double d = totalPropensity;
//               while (d < 1) {
//                       d *= 2;
//                       i-= 1;
//               }
//               lclass = i;
//       } else if (totalPropensity == 1)
//               lclass = 0;
//
//       return lclass;
//}


















