"""Retest the shared estimator and the specific competing field."""
from crossgate.test_influence import main
from .influence import FIELD,measure

def test():
    main()
    data={k:[(8,1,7.)]*12 for k in FIELD}
    data['extra']=[(8,1,6.5)]*12
    check=measure(data,[62,63,64],[(j,17) for j in range(4)],'refit',True)
    assert check['all']['leaders']==['extra'] and sorted(check['full']['leaders'])==sorted(FIELD)
    assert check['full']['layoutLeads']==check['full']['layoutTies']==4

if __name__=='__main__':test()
